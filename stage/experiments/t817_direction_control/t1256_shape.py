"""T1256 unscored lateral coordinate extraction. Only P forecasts and their indices."""
from t1178_control import *
from t1240_response import resource
from t1243_geometry import first,hit,local
from t1253_shape import sources,path,mmap
from t1246_cross import save
import numpy as np, math
X=R/'t1255_tilt_prefix'
J=R/'t1254_yaw_joint'
A=R/'t1253_drift_onset'

def relative(q,cold):
    if cold:
        return local(q,None,True)[0][:,1:2]*1000.
    return np.column_stack((q[:,:2]-q[0,:2],np.tile(q[0,3:7],(len(q),1))))

def matrix(z,device):
    import torch as t
    x,y,w,i,j,k=t.as_tensor(z,dtype=t.float64,device=device).T
    a=t.atan2(2*(w*k+i*j),1.-2*(j*j+k*k))
    v=1000*(y*t.cos(a)-x*t.sin(a))
    assert t.isfinite(v).all() and (device=='cpu' or v.is_cuda)
    return v.cpu().numpy()[:,None]

def fixture(cold):
    cases=[]
    for theta in (0.,math.pi/2,-math.pi+.01):
        q=np.zeros((3,13));q[:,3]=math.cos(theta/2);q[:,6]=math.sin(theta/2)
        q[:,:2]=[1.,-.5]
        q[1,:2]+=[math.cos(theta),math.sin(theta)]
        q[2,:2]+=[-math.sin(theta)*.003,math.cos(theta)*.003]
        v=relative(q,cold)
        if not cold:v=matrix(v,'cpu')
        assert np.max(abs(v[:,0]-[0.,0.,3.]))<1.e-9
        cases.append(v[:,0].tolist())
    g=np.asarray([[50.,51.],[49.,50.],[0.,0.]])
    assert hit(g,cold)==['both',3] and first(g<50.,cold)==[2,3]
    return cases

def worker(jobs,cold,out):
    tag='FORECAST' if cold else 'MAIN_FORECAST';banks=sources(tag);a={}
    for z,(n,i,k,L) in enumerate(jobs):
        if z%15==0:resource(out)
        q=banks[0][i,:L] if k is None else banks[1][k,:L]
        a[n]=relative(q,cold)
    return a

def forecast(src,out,role,parallel):
    cold=role=='FORECAST';m=load(X/(role+'.json'))
    assert not m['labels_read'];verify(m['arrays'])
    index=m['index'];assert set(index)==set(src['tasks'])
    p=mmap(J/(role+'_FIVE.npy'))
    jobs=[];off=0;starts=[]
    for n,v in sorted(index.items()):
        if not v['valid']:continue
        L=v['T'];assert off==v['start'] and v['i']==len(jobs) and v['k']==src['tasks'][n][0]
        m0=np.amin(p[off:off+L],axis=2)
        assert hit(m0,cold)==v['event'] and first(m0<50.,cold)==v['first50']
        jobs.append((n,v['i'],v['index'],L));starts.append(off);off+=L
    assert len(jobs)==610 and off==len(p)==547807
    rows={n:y for t in parallel(out,role,cold,jobs) for n,y in t.items()}
    values=np.concatenate([rows[n] for n,*_ in jobs])
    if not cold:values=matrix(values,'cuda')
    assert values.shape==(off,1) and np.max(abs(values[starts]))<1e-9
    return dict(index=index,steps=off,labels_read=False,axes='pre_step_lateral_mm',arrays=save(out,role+'_Y_MM',values))
