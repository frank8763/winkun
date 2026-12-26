"""T1278. Only sealed predictions. Planar ray costs and survival accounting."""
from t1178_control import *
from t1240_response import resource
from t1243_geometry import forward
from t1251_rays import cold_rays,tensor_rays
from t1246_cross import save
from concurrent.futures import ThreadPoolExecutor
import numpy as np,math,itertools,queue
D0=R/'t1260_chord_residual'
B=R/'t1245_history_slip'
E0=R/'t1262_survival_clock'
F=R/'t1264_motion_return'
H=R/'t1265_carry_near'
A=R/'t1275_axial_travel'
U=R/'t1277_front_constraint'
def perm(x):
    z=np.zeros((len(x),3))
    for p in itertools.permutations((0,1,2)):
        a=0
        for k in p:
            b=a|(1<<k);z[:,k]+=x[:,b]-x[:,a];a=b
    return z/6
def marginal(x,device):
    import torch as t
    a=t.as_tensor(x,device=device,dtype=t.float64);cols=[]
    for k in (1,2,4):
        v=[j for j in range(8) if not j&k]
        b=a[:,[j+k for j in v]]-a[:,v]
        cols.append((b[:,0]+b[:,3]+.5*(b[:,1]+b[:,2]))/3)
    return t.stack(cols,1).cpu().numpy()
def fixture():
    q=np.zeros((2,13));q[:,3]=1.
    p=np.zeros((2,2,2));p[0,:,0]=3.;p[1,:,0]=.48
    z=cold_rays(q,p)[:,1];r=tensor_rays(q,p,True).min(1)
    assert np.max(abs(z+.25*np.maximum(0.,1-r/.28)**2))<=1e-9
    assert z[0]==0. and abs(z[1]+.25*(1-.22/.28)**2)<1e-9
    x=np.arange(8,dtype=float)[None,:]**2
    m=perm(x);assert abs(m.sum()-49)<1e-9 and abs(m-marginal(x,'cpu')).max()<1e-9
    s=np.r_[1.,np.array([1.,0.,0.])[:-1]]
    assert (s*np.array([0.,1.,2.])).tolist()==[0.,1.,0.]
    return [*z.tolist(),m.tolist(),s.tolist()]
def compute(raw,cold):
    path,u,people,st,f,h,a,g=raw
    L=len(u);q=path[1:]
    s=np.r_[1.,st[:-1]];assert max(abs(s-a))<=1e-9
    p=forward(people,L,cold)
    w,x,y,z=q[:,3:7].T
    if cold:
        heading=np.angle(1.-2*(y*y+z*z)+2j*(w*z+x*y))
        masks=[]
        for j in range(8):
            t=q.copy()
            if j&1:t[:,0]+=u[:,2]/1000
            if j&2:t[:,1]+=u[:,3]/1000
            if j&4:
                theta=.5*(heading+.001*u[:,4])
                t[:,3]=np.cos(theta);t[:,4:6]=0.;t[:,6]=np.sin(theta)
            masks.append(cold_rays(t,p)[:,1])
        rays=np.stack(masks,1);parts=perm(rays)
        pos=path[:,0]+1j*path[:,1];pos[1:]+=.001*(u[:,2]+1j*u[:,3])
        progress=-80*np.diff(abs(complex(*g)-pos)).clip(-.02,.02)
    else:
        flags=np.arange(8)[None,:]
        t=np.repeat(q[:,None,:],8,axis=1)
        t[:,:,0]+=u[:,2,None]*.001*(flags&1)
        t[:,:,1]+=u[:,3,None]*.001*((flags>>1)&1)
        # Left multiplication by planar yaw rotation, retaining roll and pitch.
        b=u[:,4]/2000.;c=np.cos(b);l=np.sin(b)
        t[:,4:,3:7]=np.column_stack([c*w-l*z,c*x-l*y,c*y+l*x,c*z+l*w])[:,None,:]
        rays=tensor_rays(t.reshape(-1,13),np.repeat(p,8,axis=0))[:,1].reshape(L,8)
        parts=marginal(rays,'cuda')
        distance=np.linalg.norm(np.vstack([path[0,:2],t[:,7,:2]])-g,axis=1)
        progress=80*(distance[:-1]-distance[1:]).clip(-.02,.02)
    assert max(abs(progress*s-u[:,7]))<=1e-9 and max(abs(rays[:,0]-f[:,1]))<=1e-9
    assert max(abs(s*rays[:,0]-f[:,3]))<=1e-9
    v=np.column_stack([s,progress,rays[:,7],h[:,3],s*rays[:,7],f[:,3]-h[:,3],s[:,None]*parts])
    assert max(abs(v[:,5:].sum(1)-v[:,4]+v[:,3]))<=1e-9
    return v
def pre(src,out,tag):
    cold=tag=='FORECAST';meta=[];files={}
    for base in (D0,B,E0,F,H,A,U):
        p=base/(tag+'.json');z=load(p)
        assert not z['labels_read'];files[rel(p)]=sha(p);files.update(z.get('arrays',{}));meta.append(z.get('data',z))
    verify(files);d,b,e,f,h,a,un=meta
    def arr(folder,suffix):
        path=folder/(tag+suffix+'.npy');assert rel(path) in files
        return np.load(path,mmap_mode='r',allow_pickle=False)
    dt,st,ft,ht,at,ut=[arr(r,k) for r,k in [(D0,'_TRACE'),(E0,'_SURVIVAL'),(F,'_FLOW'),(H,'_FLOW'),(A,'_DELTA'),(U,'_DELTA')]]
    assert len(dt)==len(st)==len(ft)==len(ht)==len(at)==len(ut)==738400
    names=sorted(un['arms']);arms={};pos=0;buf=np.empty((len(dt),9))
    for n in names:
        dr=d['records'][n];v=un['arms'][n]
        assert dr['ids']==b['predictions'][n]['ids']==e['arms'][n]['ids']
        assert dr['start']==pos==v['start']==f['arms'][n]['start']==h['arms'][n]['start']==e['arms'][n]['start']==a['arms'][n]['start']
        assert dr['length']==v['length']==100*(18-src['tasks'][n][0])
        arms[n]=dict(start=pos,length=v['length']);pos+=v['length']
    assert pos==738400 and len(names)==610
    def span(n):
        r=arms[n];return slice(r['start'],r['start']+r['length'])
    def raw(n):
        sl=span(n)
        path=np.vstack([dt[sl,:13],d['records'][n]['last'][:13]])
        return path,ut[sl],b['predictions'][n]['people'],st[sl],ft[sl],ht[sl],at[sl,0],np.asarray(h['arms'][n]['goal'])
    slots=queue.SimpleQueue()
    for j in [8,9,10,11,12,13,15,24,25,26,27,28,29,31]:slots.put(j)
    def bind():os.sched_setaffinity(0,{slots.get()})
    with ThreadPoolExecutor(14,initializer=bind) as pool:
        for j in range(0,len(names),28):
            resource(out);ns=names[j:j+28]
            vals=pool.map(lambda n:compute(raw(n),True),ns) if cold else (compute(raw(n),False) for n in ns)
            for n,z in zip(ns,vals,strict=True):
                buf[span(n)]=z;orig=un['arms'][n];ten=list(orig['ten'])
                assert max(abs(sum(z[:,3])-ten[6]),abs(sum(z[:,0]*z[:,1])-ten[0]))<=1e-9
                ten[6]=math.fsum(z[:,4]) if cold else float(z[:,4].sum())
                arms[n].update(ten=ten,G=math.fsum(ten),H=orig['ten'][6],U=orig['G'])
    groups={}
    for field,prior in un['groups'].items():
        g=groups[field]={}
        for k,v in prior.items():
            ns=v['names'];w=g[k]=dict(names=ns,valid=v['valid'])
            if not v['valid']:continue
            rows=[arms[n]['ten'] for n in ns]
            if cold:
                co=[-1,1] if len(ns)==2 else [1,-1,-1,1]
                ten=[math.fsum(u*z for u,z in zip(col,co)) for col in zip(*rows)]
            else:
                q=np.array(rows);ten=(q[1]-q[0] if len(q)==2 else (q[3]-q[2])-(q[1]-q[0])).tolist()
            assert abs(math.fsum(ten)-v['U']-ten[6]+v['ten'][6])<1e-9
            w.update(ten=ten,C=math.fsum(ten),U=v['U'],H=v['ten'][6])
    return dict(inputs=files,arrays=save(out,tag+'_DELTA',buf),data=dict(arms=arms,groups=groups),
        columns='s_before raw_progress raw_near H_near C_near E_minus_H x y yaw',forecast_steps=pos,labels_read=False,internal_steps=0)
