"""Seven-packet moving circle readout. No IDs, live controller or simulation."""
import math
import numpy as np
import t963_predict as ref
def moving(points,times):
    z=np.asarray(points,float);t=np.asarray(times,float)
    if len(t)<5 or len(set(t))<3:return None
    # Distances to a circle in the decision-centered frame at each measurement time.
    mean=z.mean(axis=0)
    u=mean/max(np.linalg.norm(mean),1e-6)
    b=np.r_[mean+.23*u,0.,0.,.23]
    reg=np.diag([1.e-7,1.e-7,1.e-6,1.e-6,1.e-5])
    prior=b.copy()
    for _ in range(16):
        e=b[:2]+t[:,None]*b[2:4]-z
        d=np.maximum(np.linalg.norm(e,axis=1),1.e-9)
        n=e/d[:,None];J=np.column_stack([n,n*t[:,None],-np.ones(len(t))])
        step=np.linalg.solve(J.T@J+reg+np.eye(5)*1.e-7,J.T@(d-b[4])+reg@(b-prior))
        b-=step/max(1.,np.linalg.norm(step)/.12)
        b[4]=np.clip(b[4],.13,.50)
    rms=np.sqrt(np.mean((np.linalg.norm(b[:2]+t[:,None]*b[2:4]-z,axis=1)-b[4])**2))
    if rms>.015 or np.linalg.norm(b[2:4])>.45 or b[0]>=0. or not np.isfinite(b).all():return None
    return b
def features(h):
    assert h.shape==(7,120) and np.isfinite(h).all()
    x=ref.features(h);pts=[];ts=[]
    yaw0=math.atan2(h[-1,49],h[-1,50])
    for i,v in enumerate(h.astype(float)):
        yaw=yaw0-math.atan2(v[49],v[50])
        u,w=math.cos(yaw),math.sin(yaw)
        rot=np.array([[u,w],[-w,u]])
        ranges=v[:48]*6
        rays=ref.sensor.UV
        keep=(rays[:,0]<-.28)&(ranges<1.9)
        for xy in rays[keep]*ranges[keep,None]+[.48,0.]:
            if xy[0]>=-.08:continue
            pts.append((xy-10*v[51:53])@rot+10*h[-1,51:53].astype(float))
            ts.append((i-6)*.2)
    b=moving(pts,ts)
    if b is None:
        new=[0.,0.,0.,0.,.25]
    else:
        dx,dy,vx,vy,r=b
        tm=np.arange(9)*.2
        gap=ref.sensor.footprint(dx+(vx-x[6])*tm,dy+vy*tm,r)
        new=list(map(float,[dx,abs(dy),vx,vy*math.copysign(1.,dy),min(gap)]))
    return x[:9]+new,dict(points=len(ts),packets=len(set(ts)),fit=b is not None,estimate=b.tolist() if b is not None else None)
def synthetic():
    ts=np.repeat(np.arange(-6,1)*.2,5)
    b=np.array([-.60,.82,.01,-.22,.23])
    ang=np.tile(np.linspace(-1.56,-.12,5),7)
    pts=b[:2]+ts[:,None]*b[2:4]+b[4]*np.column_stack([np.cos(ang),np.sin(ang)])
    assert np.linalg.norm(moving(pts,ts)-b)<.001
    assert moving(pts[:4],ts[:4]) is None
    h=np.zeros((7,120),'f4');h[:,50]=1.;h[:,:48]=1.
    got=features(h)
    assert got==features(h.copy()) and not got[1]['fit'] and len(got[0])==14
    return dict(synthetic_motion=True,sparse=True,empty=True,deterministic=True,ref=ref.check())
