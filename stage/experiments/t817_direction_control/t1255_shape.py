"""Whitelisted orientation readout from unscored forecast poses only."""
from t1178_control import *
from t1240_response import resource
from t1243_geometry import first,hit,orient
from t1253_shape import sources,path,mmap
from t1246_cross import save
import numpy as np, math
X=R/'t1254_yaw_joint'
A=R/'t1253_drift_onset'
def vertical(q):
    v=-q[:,4:7];s=q[:,3:4];k=np.array([0.,0.,1.])
    return k+2*np.cross(v,np.cross(v,k)+s*k)
def matrix(q,on_gpu):
    if on_gpu:
        import torch as t
        w,i,j,k=t.as_tensor(q[:,3:7].copy(),dtype=t.float64,device='cuda').T
        r=t.stack([2*(i*k-w*j),2*(j*k+w*i),1.-2*(i*i+j*j)],1)
        assert r.is_cuda and t.isfinite(r).all()
        return r.cpu().numpy()
    w,i,j,k=q[:,3:7].T
    return np.stack([2*(i*k-w*j),2*(j*k+w*i),1.-2*(i*i+j*j)],1)
def angle(a,b,cold):
    if cold:
        d=a-b
        chord=np.sqrt(np.sum(d*d,axis=1))
        return 2000*np.arcsin(np.clip(chord/2,0.,1.))
    return 2000*np.arcsin(np.minimum(1.,.5*np.linalg.norm(a-b,axis=1)))
def fixture(cold):
    q=np.zeros((3,13));q[0,3]=1.;q[1,3:5]=[math.cos(.04),math.sin(.04)];q[2,3:6]=[-math.cos(.12),0.,math.sin(.12)]
    u=q.copy();u[:,3:7]=orient(q,np.array([.7,-2.8,3.13]),cold)
    f=vertical if cold else lambda z:matrix(z,False)
    a=f(q);b=f(u);t=angle(b,np.tile([0.,0.,1.],(3,1)),cold)
    assert np.max(abs(a-b))<1e-12 and np.max(abs(t-[0.,80.,240.]))<1e-9
    return [a.tolist(),b.tolist(),t.tolist()]
def worker(jobs,cold,out):
    tag='FORECAST' if cold else 'MAIN_FORECAST'
    src=sources(tag);result={}
    for j,(n,i,k,L) in enumerate(jobs):
        if j%10==0:resource(out)
        q=path(src,i,k,L,cold)
        result[n]=vertical(q) if cold else q
    return result
def forecast(src,out,role,parallel):
    cold=role=='FORECAST';m=load(X/(role+'.json'))
    assert not m['labels_read'];verify(m['arrays'])
    index=m['index'];assert set(index)==set(src['tasks'])
    p=mmap(X/(role+'_FIVE.npy'))
    jobs=[];off=0
    for n,v in sorted(index.items()):
        if not v['valid']:continue
        L=v['T'];assert off==v['start'] and v['i']==len(jobs) and v['k']==src['tasks'][n][0]
        m0=np.amin(p[off:off+L],axis=2)
        assert hit(m0,cold)==v['event'] and first(m0<50.,cold)==v['first50']
        jobs.append((n,v['i'],v['index'],L));off+=L
    assert len(jobs)==610 and off==len(p)==547807
    rows={n:y for t in parallel(out,role,cold,jobs) for n,y in t.items()}
    if cold:vectors=np.concatenate([rows[n] for n,*_ in jobs])
    else:vectors=matrix(np.concatenate([rows[n] for n,*_ in jobs]),True)
    assert np.max(abs(np.sum(vectors**2,1)-1))<=1e-9
    return dict(index=index,steps=off,labels_read=False,axes='world_vertical_in_body_frame',arrays=save(out,role+'_VERTICAL',vectors))
