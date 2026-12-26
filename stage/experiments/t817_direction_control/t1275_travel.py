"""T1275. Prediction-only progress contrasts. No outcome reader or simulator."""
from t1178_control import *
from t1240_response import resource
from t1246_cross import save
from concurrent.futures import ThreadPoolExecutor
import math,queue,numpy as np
DR=R/'t1260_chord_residual'
Z=R/'t1274_common_progress'
K=R/'t1268_relative_progress'
W=R/'t1271_drive_impulse'
Y=R/'t1273_clipped_impulse'
COL='dx Rx Cx U Rx_minus_U Rwheel Rresidual Rprojection Cwheel Cresidual Cprojection R01 C01 R02 C02 absR absC survival_range'
def cpu_arm(args):
    q,t,g,w,y=args
    n=len(w);s=t[:,0]
    base=q[:,0]+1j*q[:,1]
    a,b,c,d=q[:-1,3:7].T
    rot=1-2*(c*c+d*d)+2j*(a*d+b*c)
    rot=rot/abs(rot)
    def body(z):
        p=base+np.r_[0.,.001*(z[:,2]+1j*z[:,3])]
        u=rot*np.exp(1j*np.r_[0.,z[:-1,4]/1000])
        axial=(np.diff(p)*u.conj()).real
        return p,u,axial
    pw,uw,bw=body(w);py,uy,by=body(y)
    # L and R are rolling distance differences since the common anchor, in mm.
    wh=y[:,:2]-w[:,:2];wh=wh-wh[99];wh[:100]=0.
    roll=.0005*wh.sum(1)
    delta=by-bw;delta[:100]=0.
    B=np.cumsum(delta)
    X=(py-pw).real[1:]
    res=delta-np.diff(np.r_[0.,roll])
    new=py-np.r_[0.,np.cumsum(res*uy)]
    G=complex(*g)
    den=abs(G-pw[1:])+abs(G-py[1:])
    coeff=np.divide(80*(2*G-pw[1:]-py[1:]).real,den,out=np.zeros(n),where=den>0)
    endpoint=np.column_stack([roll,B-roll,X-B])*coeff[:,None]
    parts=np.diff(endpoint,axis=0,prepend=np.zeros((1,3)))
    change=1000*(new[1:]-base[1:])
    pa=-np.diff(abs(G-new)).clip(-.02,.02)*80*s
    return np.column_stack([s,t[:,2],parts,change.real,change.imag,pa,wh,1000*(B-roll),1000*(X-B)])
def gpu_arms(batch,device='cuda'):
    import torch as T
    def cast(xs):return T.as_tensor(np.stack(xs),dtype=T.float64,device=device)
    q,t,g,w,y=map(cast,zip(*batch))
    base=q[:,:,:2]
    a,b,c,d=q[:,:-1,3:7].unbind(2)
    yaw=T.atan2(2*(a*d+b*c),1-2*(c*c+d*d))
    def decode(z):
        p=base.clone();p[:,1:]+=z[:,:,2:4]/1000
        theta=yaw.clone();theta[:,1:]+=z[:,:-1,4]*.001
        unit=T.stack([theta.cos(),theta.sin()],-1)
        dp=p.diff(dim=1)
        return p,unit,(dp*unit).sum(-1)
    pw,uw,bw=decode(w);py,uy,by=decode(y)
    wheel=y[:,:,:2].diff(dim=1,prepend=y[:,:1,:2])-w[:,:,:2].diff(dim=1,prepend=w[:,:1,:2])
    wheel[:,:100]=0.
    l=wheel.mean(-1)*.001
    u=by-bw;u[:,:100]=0.
    # Direct longitudinal replacement and preservation of the lateral increment.
    left=T.stack([-uy[:,:,1],uy[:,:,0]],-1)
    step=py.diff(dim=1)
    newstep=(bw+l).unsqueeze(-1)*uy+(step*left).sum(-1,keepdim=True)*left
    newstep[:,:100]=step[:,:100]
    shift=(newstep-step).cumsum(1);new=py.clone();new[:,1:]+=shift
    # X minus body travel by resolving both lateral and axial motion.
    def projection(p,v,b):
        cross=p.diff(dim=1)[:,:,1]*v[:,:,0]-p.diff(dim=1)[:,:,0]*v[:,:,1]
        return (v[:,:,0]-1)*b-v[:,:,1]*cross
    proj=projection(py,uy,by)-projection(pw,uw,bw);proj[:,:100]=0.
    dist=T.stack([l,u-l,proj],-1).cumsum(1)
    dw=g[:,None]-pw[:,1:];dy=g[:,None]-py[:,1:]
    den=dw.norm(dim=-1)+dy.norm(dim=-1)
    coef=(dw[:,:,0]+dy[:,:,0])*80/T.where(den>0,den,1.)
    ep=coef.unsqueeze(-1)*dist
    parts=ep.diff(dim=1,prepend=T.zeros_like(ep[:,:1]))
    rho=(g[:,None]-new).norm(dim=-1)
    p=80*(rho[:,:-1]-rho[:,1:]).clamp(-.02,.02)*t[:,:,0]
    return T.cat([t[:,:,:1],t[:,:,2:3],parts,1000*shift+y[:,:,2:4],p.unsqueeze(-1),wheel.cumsum(1),1000*dist[:,:,1:]],-1).cpu().numpy()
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
    jobs=[];answers=[]
    for mode in range(4):
        q=np.zeros((201,13));q[:,3]=1.
        w=np.zeros((200,8));y=w.copy();t=np.ones((200,7))
        z=np.arange(1.,101.)*.1
        if mode in [0,1,2]:y[100:,:2]=z[:,None]
        if mode==0:y[100:,2]=z
        if mode==2:y[99:,4]=500*math.pi;y[100:,3]=z
        if mode==3:
            y[:,:2]=[[2.,4.]];y[99:,4]=500*math.pi;q[101:,0]=.001*z
        jobs.append((q,t,np.array([1.,.5]),w,y))
    gold=[[10.,0.,0.],[10.,-10.,0.],[10.,0.,-10.],[0.,-10.,10.]]
    independent=[cpu_arm(a) for a in jobs]
    for z,h,target in zip(independent,gpu_arms(jobs,'cpu'),gold,strict=True):
        assert np.max(abs(z-h))<=1e-9 and np.max(abs(z[:100,2:5]))<=1e-9
        result=[float(np.mean(z[-1,8:10])),*z[-1,10:].tolist()]
        assert np.max(abs(np.subtract(result,target)))<1e-9
        answers.append(result)
    return answers
def pre(src,out,tag):
    cold=tag=='FORECAST'
    files={};meta=[]
    for base in (DR,Z,K,W,Y):
        path=base/(tag+'.json');p=load(path);assert not p['labels_read']
        files[rel(path)]=sha(path);files.update(p.get('arrays',{}));meta.append(p)
    verify(files)
    d,e,k,w,y=meta;e=e['data'];k=k['data'];w=w['data'];y=y['data']
    def arr(folder,suffix):
        path=folder/(tag+suffix+'.npy');assert rel(path) in files
        return np.load(path,mmap_mode='r',allow_pickle=False)
    dt,st,wt,yt=[arr(base,suffix) for base,suffix in [(DR,'_TRACE'),(Z,'_DELTA'),(W,'_DELTA'),(Y,'_DELTA')]]
    assert len(dt)==len(st)==len(wt)==len(yt)==738400
    names=sorted(w['arms']);assert names==sorted(y['arms'])==sorted(k['arms']) and len(names)==610
    pos=0;arms={};buf=np.empty((len(dt),12))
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
        path=np.vstack([dt[sl,:7],a['last'][:7]])
        return path,st[sl],np.array(k['arms'][n]['goal'])/1000,wt[sl],yt[sl]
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
                    assert np.isfinite(z).all() and np.max(abs(z[:100,1:7]))<1e-9
                    assert np.max(abs(z[:100,8:]))<=1e-9
                    assert np.max(abs(z[:,2:5].sum(1)-st[sl,2]))<=1e-9
                    assert np.max(abs(z[:100,7]-yt[sl,7][:100]))<=1e-9
                    assert np.max(abs(z[:,8:10].mean(1)+z[:,10]+z[:,11]-yt[sl,2]+wt[sl,2]))<=1e-9
                    ten=y['arms'][n]['ten'].copy()
                    ten[0]=math.fsum(z[:,7]) if cold else float(z[:,7].sum())
                    end=yt[sl][99::100,:7].copy();end[:,2:4]=z[99::100,5:7]
                    arms[n].update(ten=ten,G=math.fsum(ten),endpoints=end.tolist(),travel=z[99::100,8:].tolist())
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
        def fetch(job):return [buf[span(n),:5] for n in job[2]]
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
                    prior=e['groups'][field][key]
                    assert prior['names']==ns and abs(Y0-prior['Y'])<=1e-9 and abs(W0-prior['W'])<=1e-9
                    target=np.array(prior['beats'])[:,[5,8]]
                    assert np.max(abs(a[:,1:3]-target))<=1e-9 and np.max(abs(a[:,0]-target.sum(1)))<=1e-9
                    data=[arms[n]['ten'] for n in ns]
                    if cold:
                        coef=[-1,1] if len(ns)==2 else [1,-1,-1,1]
                        new=[math.fsum(i*j for i,j in zip(coef,col)) for col in zip(*data)]
                        A=math.fsum(new)
                    else:
                        v=np.array(data);new=(v[1]-v[0] if len(ns)==2 else (v[3]-v[2])-(v[1]-v[0])).tolist()
                        A=float(np.sum(new))
                    u=y['groups'][field][key]['ten']
                    assert np.max(abs(np.subtract(new[1:],u[1:])))<=1e-9
                    assert abs(A-Y0+u[0]-new[0])<=1e-9
                    groups[field][key].update(W=W0,Y=Y0,A=A,ten=new,beats=beats,total=total)
    assert [len(groups[k]) for k in ('pairs','registered','squares')]==[192,448,64]
    return dict(data=dict(arms=arms,groups=groups),inputs=files,arrays=save(out,tag+'_DELTA',buf),
       step_columns='before dx wheel residual projection A_minus_D_x_mm A_minus_D_y_mm weighted_A left_mm right_mm residual_mm projection_mm',beat_columns=COL,
       forecast_steps=pos,labels_read=False,internal_steps=0)
