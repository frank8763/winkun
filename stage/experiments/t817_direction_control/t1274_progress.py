"""T1274. Prediction-only progress contrasts. No outcome reader or simulator."""
from t1178_control import *
from t1240_response import resource
from t1246_cross import save
from concurrent.futures import ThreadPoolExecutor
import math,queue,numpy as np
DR=R/'t1260_chord_residual'
SV=R/'t1262_survival_clock'
K=R/'t1268_relative_progress'
W=R/'t1271_drive_impulse'
Y=R/'t1273_clipped_impulse'
COL='total R C U R_minus_U Rx Ry Rclip Cx Cy Cclip R01 C01 R02 C02 absR absC survival_range'
def cpu_arm(args):
    base,s,g,wa,ya=args
    def distance(z):
        pos=base.copy()
        pos[1:]+=z[:,2:4]*.001
        r=g-pos
        u=np.hypot(r[:,0],r[:,1])
        return r,u,80*np.clip(-np.diff(u),-.02,.02)
    a,ra,p=distance(wa);b,rb,q=distance(ya)
    den=ra+rb
    h=80*(a+b)*(a-b)/np.where(den==0,1,den)[:,None]
    dx,dy=np.diff(h,axis=0).T
    return np.stack([s,q-p,dx,dy,q-p-dx-dy,p*s,q*s],axis=-1)
def gpu_arms(batch):
    import torch as t
    def cast(x):return t.as_tensor(np.stack(x),dtype=t.float64,device='cuda')
    base,s,g,w,y=map(cast,zip(*batch))
    pos=base[:,None].expand(-1,2,-1,-1).clone()
    pos[:,:,1:]+=t.stack((w,y),1)[:,:,:,2:4]/1000
    r=g[:,None,None]-pos
    u=t.linalg.vector_norm(r,dim=-1)
    p,q=((u[:,:,:-1]-u[:,:,1:]).clamp(-.02,.02)*80).unbind(1)
    den=u.sum(1).unsqueeze(-1)
    h=80*(2*g[:,None]-pos.sum(1))*(pos[:,1]-pos[:,0])/t.where(den>0,den,1.)
    dx,dy=h.diff(dim=1).unbind(-1)
    return t.stack((s,q-p,dx,dy,(q-p)-(dx+dy),s*p,s*q),-1).cpu().numpy()
def cpu_contrast(rows):
    # Independent calculation by directed edges, for each 2 ms step.
    def edge(i,j):
        a,b=rows[i],rows[j]
        s,t=a[:,:1],b[:,:1];x,y=a[:,1:5],b[:,1:5]
        return np.stack([.5*(s+t)*(y-x),.5*(t-s)*(x+y),y-x])
    if len(rows)==2:
        one=two=edge(0,1)
    else:
        one=edge(2,3)-edge(0,1);two=edge(1,3)-edge(0,2)
    r,c,u=(one+two)*.5
    h=np.stack([z[:,0] for z in rows])
    cols=np.column_stack([r[:,0]+c[:,0],r[:,0],c[:,0],u[:,0],r[:,0]-u[:,0],r[:,1:],c[:,1:],
            one[0,:,0],one[1,:,0],two[0,:,0],two[1,:,0],abs(r[:,0]),abs(c[:,0]),np.ptp(h,axis=0)])
    return [[math.fsum(z) for z in b.T] for b in cols.reshape(-1,100,len(COL.split()))]
def gpu_contrasts(batch,device):
    import torch as t
    x=t.as_tensor(np.stack(batch),dtype=t.float64,device=device)
    n=x.shape[1]
    if n==2:
        m=[[1,1],[-1,1]]
    else:
        m=[[1,1,1,1],[-1,1,-1,1],[-1,-1,1,1],[1,-1,-1,1]]
    h=t.tensor(m,device=device,dtype=t.float64)
    z=t.einsum('ij,bjlk->bilk',h,x[:,:,:,:5])/n
    a=z[:,:,:,:1];b=z[:,:,:,1:]
    r=n*a[:,0]*b[:,-1];c=n*a[:,-1]*b[:,0]
    u=n*b[:,-1, :,0]
    if n==4:
        f=4*a[:,2]*b[:,1];g=4*a[:,1]*b[:,2]
        r1,c1,r2,c2=r+f,c+g,r+g,c+f
        r=r+.5*(f+g);c=c+.5*(f+g)
    else:r1,c1,r2,c2=r,c,r,c
    v=x[:,:,:,0]
    total=t.einsum('i,bil->bl',h[-1],v*x[:,:,:,1])
    o=t.stack([total,r[:,:,0],c[:,:,0],u,r[:,:,0]-u,*r[:,:,1:].unbind(-1),*c[:,:,1:].unbind(-1),
           r1[:,:,0],c1[:,:,0],r2[:,:,0],c2[:,:,0],r[:,:,0].abs(),c[:,:,0].abs(),v.amax(1)-v.amin(1)],-1)
    return o.reshape(len(batch),-1,100,len(COL.split())).sum(2).cpu().tolist()
def fixture():
    cases=[([.5,.5],[1.,3.],[1.,0.]),([.5,1.],[2.,2.],[0.,1.]),
           ([0.,1.],[2.,4.],[1.,3.]),([0.,1.,0.,1.],[-1.,-1.,1.,1.],[1.,1.])]
    ans=[]
    for s,d,expect in cases:
        a=np.zeros((len(s),100,7));a[:,0,0]=s;a[:,0,1]=a[:,0,2]=d
        x=cpu_contrast(a)[0];y=gpu_contrasts([a],'cpu')[0][0]
        assert max(abs(np.subtract(x,y)))<1e-9 and x[1:3]==expect
        ans.append(x)
    return ans
def pre(src,out,tag):
    cold=tag=='FORECAST'
    files={};meta=[]
    for base in (DR,SV,K,W,Y):
        path=base/(tag+'.json');p=load(path);assert not p['labels_read']
        files[rel(path)]=sha(path);files.update(p.get('arrays',{}));meta.append(p)
    verify(files)
    d,e,k,w,y=meta;k=k['data'];w=w['data'];y=y['data']
    def arr(folder,suffix):
        path=folder/(tag+suffix+'.npy');assert rel(path) in files
        return np.load(path,mmap_mode='r',allow_pickle=False)
    dt,st,wt,yt=[arr(base,suffix) for base,suffix in [(DR,'_TRACE'),(SV,'_SURVIVAL'),(W,'_DELTA'),(Y,'_DELTA')]]
    assert len(dt)==len(st)==len(wt)==len(yt)==738400
    names=sorted(w['arms']);assert names==sorted(y['arms'])==sorted(k['arms']) and len(names)==610
    pos=0;arms={};buf=np.empty((len(dt),7))
    for n in names:
        a=d['records'][n];b,c=w['arms'][n],y['arms'][n]
        assert a['k']==b['k']==c['k']==src['tasks'][n][0]
        assert a['start']==pos==e['arms'][n]['start']==b['start']==c['start']
        assert a['length']==b['length']==c['length']==100*(18-a['k'])
        assert np.max(abs(np.subtract(b['ten'][1:],c['ten'][1:])))<=1e-9
        arms[n]=dict(start=pos,length=a['length'],k=a['k']);pos+=a['length']
    assert pos==len(buf)
    def span(n):
        a=arms[n];j=a['start'];return slice(j,j+a['length'])
    def raw(n):
        sl=span(n);a=d['records'][n]
        path=np.vstack([dt[sl,:2],a['last'][:2]])
        return path,np.r_[1.,st[sl][:-1]],np.array(k['arms'][n]['goal'])/1000,wt[sl],yt[sl]
    cores=queue.SimpleQueue()
    for c in [8,9,10,11,12,13,15,24,25,26,27,28,29,31]:cores.put(c)
    def bind():os.sched_setaffinity(0,{cores.get()})
    with ThreadPoolExecutor(14,initializer=bind) as pool:
        for length in (1200,1300):
            ns=[n for n in names if arms[n]['length']==length]
            for j in range(0,len(ns),56):
                resource(out);batch=ns[j:j+56]
                vals=pool.map(lambda n:cpu_arm(raw(n)),batch) if cold else gpu_arms([raw(n) for n in batch])
                for n,z in zip(batch,vals,strict=True):
                    sl=span(n);buf[sl]=z
                    assert np.max(abs(z[:100,1:5]))<1e-9 and np.min(z[:,0])>=-1e-9 and np.max(z[:,0])<=1+1e-9
                    assert np.max(abs(z[:,5]-wt[sl,7]))<1e-9 and np.max(abs(z[:,6]-yt[sl,7]))<1e-9
                    assert np.max(abs(z[:,1]*z[:,0]-(z[:,6]-z[:,5])))<1e-9
                    arms[n].update(zero_steps=int(np.sum(z[:,0]==0)),total=math.fsum(z[:,6]-z[:,5]))
                    assert abs(arms[n]['total']-y['arms'][n]['G']+w['arms'][n]['G'])<=1e-9
        groups={};jobs={}
        for field,rows in y['groups'].items():
            g=groups[field]={}
            for key,rec in rows.items():
                old=w['groups'][field][key];ns=rec['names']
                assert old['valid']==rec['valid'] and old['names']==ns
                g[key]=dict(valid=rec['valid'],names=ns)
                if not rec['valid']:continue
                assert len({arms[n]['length'] for n in ns})==1 and len(ns)==(4 if field=='squares' else 2)
                jobs.setdefault((len(ns),arms[ns[0]]['length']),[]).append((field,key,ns))
        def fetch(job):return [buf[span(n)] for n in job[2]]
        for todo in jobs.values():
            for j in range(0,len(todo),48):
                resource(out);batch=todo[j:j+48]
                vals=pool.map(lambda job:cpu_contrast(fetch(job)),batch) if cold else gpu_contrasts([fetch(job) for job in batch],'cuda')
                for (field,key,ns),beats in zip(batch,vals,strict=True):
                    Y0=y['groups'][field][key]['Y'];W0=w['groups'][field][key]['W']
                    a=np.asarray(beats)
                    assert np.max(abs(a[0,:17]))<=1e-9
                    for l,h in [(1,3),(5,11),(11,13),(13,15)]:
                        assert max(abs(a[:,0]-a[:,l:h].sum(1)))<=1e-9
                    assert max(abs(a[:,1]-a[:,5:8].sum(1)))<=1e-9 and max(abs(a[:,2]-a[:,8:11].sum(1)))<=1e-9
                    total=[math.fsum(col) for col in a.T] if cold else a.sum(0).tolist()
                    assert abs(total[0]-Y0+W0)<=1e-9
                    z=W0+total[1] if cold else Y0-total[2]
                    groups[field][key].update(W=W0,Y=Y0,Z=z,beats=beats,total=total)
    assert [len(groups[k]) for k in ('pairs','registered','squares')]==[192,448,64]
    return dict(data=dict(arms=arms,groups=groups),inputs=files,arrays=save(out,tag+'_DELTA',buf),
       step_columns='before d dx dy clip weighted_W weighted_Y',beat_columns=COL,
       forecast_steps=pos,labels_read=False,internal_steps=0)
