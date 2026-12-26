"""Causal two-horizon contact probe. No episode metadata or privileged observation input."""
import math
import numpy as np
from t917_risk import UV
TIMES=np.arange(101)*.02
NAMES=['gap_now','min04','min08','ttc_2s','left','right','track_age','speed','prev_drive','prev_turn','valid']

def footprint(x,y,r):
    # Planar chassis and wheel projections in the body frame.
    ax,ay=np.abs(x),np.abs(y)
    box=np.hypot(np.maximum(0,ax-.43),np.maximum(0,ay-.27))
    wheel=np.hypot(np.maximum(0,abs(ax-.30)-.12),np.maximum(0,abs(ay-.27)-.035))
    return np.minimum(box,wheel)-r

def arcs(packet,ego,rot):
    ranges=packet[:48]*6
    ids=np.flatnonzero(ranges<4.7)
    groups=np.split(ids,np.flatnonzero((np.diff(ids)>1)|(abs(np.diff(ranges[ids]))>.38))+1)
    for idx in groups:
        if not 3<=len(idx)<=35:continue
        pts=UV[idx]*ranges[idx,None]
        mid=pts.mean(0);a=pts-mid
        sq=(a*a).sum(1)
        center=np.linalg.lstsq(2*a,sq-sq.mean(),rcond=None)[0]
        rad=np.linalg.norm(a-center,axis=1)
        if .13<rad.mean()<.6 and np.ptp(rad)<.012 and center@mid>0:
            yield ego+(mid+center+[.48,0.])@rot,float(rad.mean())

def summarize(candidates,k,ego,rot,x):
    now=left=right=1.;ttc=2.02;g4=g8=1.;age=0.
    for last,pos,v,r in candidates:
        dt=(k-last)*.2
        rel=(pos+v*dt-ego)@rot.T
        vel=v@rot.T-x[53:55]
        delta=rel+TIMES[:,None]*vel
        gaps=footprint(delta[:,0],delta[:,1],r)
        if gaps[0]<now:now=float(gaps[0])
        if rel[1]>=0:left=min(left,float(gaps[0]))
        else:right=min(right,float(gaps[0]))
        g4=min(g4,float(gaps[:21].min()))
        if gaps[:41].min()<g8:
            g8=float(gaps[:41].min());age=dt
        future=np.flatnonzero(gaps<=0)
        if len(future):ttc=min(ttc,float(TIMES[future[0]]))
    return [now,g4,g8,ttc,left,right,age,float(x[56]),*x[117:119],float(bool(candidates))]

def features(states):
    # Integrate yaw incrementally. Constant heading offset cancels in the local frame.
    hist=[];memory=[];data=[];yaw=0.
    for k,packet in enumerate(states):
        x=packet.astype(float)
        if k:yaw+=.4*x[55]
        rot=np.array([[math.cos(yaw),math.sin(yaw)],[-math.sin(yaw),math.cos(yaw)]])
        ego=-10*x[51:53]@rot
        obs=list(arcs(x,ego,rot))
        hist=[q for q in hist if k-q[0]<=4]
        fresh=[]
        for pos,r in obs:
            matched=[]
            for j,prev,rad in hist:
                v=(pos-prev)/((k-j)*.2)
                if abs(rad-r)<.008 and np.linalg.norm(v)<.35:matched.append((j,v))
            if not matched:continue
            v=min(matched,key=lambda z:z[0])[1]
            fresh.append((k,pos,v,r))
        hist.extend((k,pos,r) for pos,r in obs)
        memory=[q for q in memory if k-q[0]<=50 and all(abs(q[3]-r)>.008 for _,_,_,r in fresh)]
        memory=fresh+memory
        data.append([summarize(memory,k,ego,rot,x),summarize(fresh,k,ego,rot,x)])
    return np.asarray(data)

def design(a,h):
    # Sentinel TTC 2.02 means no projected contact within 2 seconds.
    t=h*.002
    gap=a[:,1 if h==200 else 2]
    return np.column_stack([np.ones(len(a)),np.clip(gap/.04,-5.,5.),
        np.clip((a[:,3]-t)/.25,-4.,4.),np.clip(a[:,0]/.08,-3.,4.),
        a[:,6]/10.,a[:,7]/.18,a[:,8],a[:,9],a[:,10]])

def sigmoid(z):
    return 1./(1.+np.exp(-np.clip(z,-60.,60.)))

def fit(X,y,guard):
    w=np.zeros(X.shape[1])
    penalty=np.full(len(w),.25);penalty[0]=0
    def loss(b):
        z=X@b
        return float((np.logaddexp(0,z)-y*z).sum()+.5*(b*b)@penalty)
    assert 0<y.sum()<len(y)
    for k in range(32):
        guard()
        prob=sigmoid(X@w)
        grad=X.T@(prob-y)+penalty*w
        H=(X.T*(prob*(1.-prob)))@X+np.diag(penalty)
        if max(abs(grad))<1e-8:break
        delta=np.linalg.solve(H,grad)
        step=1.
        while step>1e-7 and loss(w-step*delta)>loss(w):step*=.5
        w-=step*delta
    assert np.isfinite(w).all()
    return dict(weights=w.tolist(),n=len(y),positives=int(y.sum()),loss=loss(w),iterations=k+1)

def labels(row,h):
    lead=row['steps']-100*np.arange(row['decisions'])
    use=(lead>=h)|(row['outcome'] in ('arrival','collision'))
    return lead,use,(lead<=h)&(row['outcome']=='collision')
