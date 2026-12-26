"""Single actor with causal rear-motion memory and a paired constraint update."""
import math
import numpy as np
import t917_risk as prior

class Rear:
    def __init__(self,keep=True):
        self.keep=keep
        self.history=[]
        self.saved=None
        self.k=0

    def __call__(self,packet):
        x=np.asarray(packet,dtype=float)
        angle=math.atan2(x[49],x[50])
        if not self.k:self.start=angle
        h=self.start-angle
        mat=np.array([[math.cos(h),math.sin(h)],[-math.sin(h),math.cos(h)]])
        ego=-10*x[51:53]@mat
        r=6*x[:48]
        ix=np.flatnonzero(r<4.7)
        observations=[]
        for g in np.split(ix,np.flatnonzero((np.diff(ix)>1)|(abs(np.diff(r[ix]))>.38))+1):
            if not 2<=len(g)<=35:continue
            pts=prior.UV[g]*r[g,None]
            m=pts.mean(0);a=pts-m
            if len(g)>=3:
                v=(a*a).sum(1)
                off=np.linalg.lstsq(2*a,v-v.mean(),rcond=None)[0]
                rad=np.linalg.norm(a-off,axis=1);size=float(rad.mean())
                if not .13<size<.60 or np.ptp(rad)>.012 or off@m<=0:continue
            else:
                # A chord only continues a previously observed arc.
                delta=pts[1]-pts[0]
                half=np.linalg.norm(delta)*.5
                if half<1e-5:continue
                unit=np.array([delta[1],-delta[0]])/(2*half)
                if unit@m<0:unit=-unit
                matches=[]
                for k,pos,size0 in self.history:
                    if self.k-k>3 or size0<=half:continue
                    off0=unit*math.sqrt(size0*size0-half*half)
                    gap=np.linalg.norm(ego+(m+off0+[.48,0.])@mat-pos)
                    if gap<.07*(self.k-k):matches.append((gap,size0,off0))
                if not matches:continue
                _,size,off=min(matches,key=lambda z:z[0])
            observations.append((self.k,ego+(m+off+[.48,0.])@mat,size))
        active=[]
        for k,pos,size in observations:
            rel=(pos-ego)@mat.T
            if rel[0]>.15:continue
            pairs=[]
            for j,before,rad in self.history:
                elapsed=(k-j)*.2
                if .4<=elapsed<=.8 and abs(size-rad)<.015:
                    vel=(pos-before)/elapsed
                    if np.linalg.norm(vel)<.33:pairs.append((elapsed,vel))
            if not pairs:continue
            vel=max(pairs,key=lambda z:z[0])[1]
            if self.saved is not None:
                tick,last,v,_=self.saved
                if np.linalg.norm(last+v*((k-tick)*.2)-pos)<.15:self.saved=None
            if np.linalg.norm(vel)>.055 and vel@(pos-ego)<-.015:
                active.append((np.linalg.norm(rel),k,pos,vel,size))
        if active:self.saved=min(active,key=lambda z:z[0])[1:]
        self.history=[o for o in self.history if self.k-o[0]<4]+observations
        self.k+=1
        if self.saved is None:return 0.,0.,-1.
        k,pos,vel,size=self.saved
        age=(self.k-1-k)*.2
        if age>(6. if self.keep else 0.):return 0.,0.,-1.
        gap=pos+age*vel-ego
        tau=-float(gap@vel)/float(vel@vel)
        if not 0<tau<12.:return 0.,0.,-1.
        miss=np.linalg.norm(gap+tau*vel)
        strength=float(np.clip((size+1.-miss)/.45,0.,1.)*(1.-age/8.))
        side=math.tanh(float((vel@mat.T)[1])/.08)
        return strength,strength*side,age

def make(L,theta,keep=True):
    """Both means are learned residuals. No downstream override."""
    q=prior.make(L,2.)
    reset=q.reset_noise
    location=q.location
    q.features=[]
    def clear():
        reset();q.rear=Rear(keep);q.features.clear()
    def joint(h,n):
        mu=location(h,n)
        a,b,age=q.rear(q.packet)
        f=np.array([a,b])*q.risk[-1]
        q.features.append([*f,age])
        return mu+L.torch.as_tensor((np.asarray(theta)*f)[None],dtype=mu.dtype)
    q.reset_noise=clear;q.location=joint
    return q

def paired_gradient(batch,dual,eps):
    """Shape (orthogonal directions, signs -/+, out/in, return/collision/rear exposure).
    Matched front traffic, initial state and perturbation within each out/in pair.
    """
    z=np.asarray(batch,dtype=float)
    assert z.shape==(2,2,2,3) and np.isfinite(z).all() and eps>0
    assert (z[:,:,:,1:]>=0).all() and (z[:,:,:,1:]<=1).all()
    costs=np.stack((z[:,:,:,1].mean(2),np.maximum(0.,z[:,:,1,2]-z[:,:,0,2])),axis=2)
    lam=np.maximum(0.,np.asarray(dual)+costs.mean((0,1))-[1/24,.05])
    value=z[:,:,:,0].mean(2)-costs@lam
    dirs=np.array([[1.,1.],[1.,-1.]])
    return (value[:,1]-value[:,0])@dirs/(4*eps),lam

def exposure(xy,person,horizon=22000):
    """Training label only. One-second trailing displacement, two-second recovery."""
    assert len(xy)==len(person)<=horizon
    idx=np.arange(len(xy))
    speed=np.linalg.norm(xy-xy[np.maximum(idx-500,0)],axis=1)
    last=np.maximum.accumulate(np.where((idx>=500)&(speed<.025),idx,-1001))
    gap=person-xy
    dot=np.sum(gap*np.diff(person,axis=0,prepend=person[:1]),axis=1)
    return np.count_nonzero((idx-last<=1000)&(dot<0)&(np.linalg.norm(gap,axis=1)<1.5))/horizon
