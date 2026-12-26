"""T955 deterministic mean ablation. Actor observations only, no simulator callbacks."""
import math
import numpy as np
import t952_policy as old
from t917_risk import UV

def points(x):
    r=6*x[:48].astype(float)
    return UV[r<4.7]*r[r<4.7,None]+[.48,0.]

def corner_gap(x):
    # Approximate front corner clearance from endpoints in a 0.25 m forward sweep.
    xy=points(x)
    v=xy[(xy[:,0]>.43)&(xy[:,0]<.68)&(np.abs(xy[:,1])>.10)]
    return float(np.maximum(0,np.abs(v[:,1])-.27).min(initial=6.))

def local(mem,x,obj):
    c,s=math.cos(mem.yaw),math.sin(mem.yaw)
    rot=np.array([[c,s],[-s,c]])
    return obj.at(mem.k)@rot.T+10*x[51:53].astype(float),obj.vel@rot.T

def clearance(mem,x):
    # A conservative rectangle swept forward by .14 m during the next second.
    # The whole sweep is reserved at each instant. Use segment/box lower bounds.
    xy=points(x)
    xy=xy[xy[:,0]>.43]
    result=float(np.hypot(np.maximum(0,xy[:,0]-.57),np.maximum(0,abs(xy[:,1])-.305)).min(initial=6.))
    for a in mem.tracks:
        if a.hits<2:continue
        p,v=local(mem,x,a)
        lo,hi=np.minimum(p,p+v),np.maximum(p,p+v)
        if hi[0]+a.r+old.padding(a,mem.k)<.43:continue
        dx=max(0.,lo[0]-.57,.43-hi[0])
        dy=max(0.,lo[1]-.305,-.305-hi[1])
        result=min(result,math.hypot(dx,dy)-a.r-old.padding(a,mem.k))
    return float(result)

class Gate:
    def __init__(self):
        self.target=None
        self.streak={}
        self.used=False
        self.ramp=0
        self.wall=False
        self.begin=None
        self.armed=-1
        self.lost=False

    def read(self,mem,x,drive):
        k=mem.k
        if k==0:self.wall=6*float(min(x[8:40]))<math.hypot(.43,.395000001)
        if self.wall and self.begin is None and k>=3 and corner_gap(x)<.06:
            self.begin=k
        pulse=self.begin is not None and k-self.begin<4
        room=clearance(mem,x)
        # Confirm the same returning echo in four consecutive packets. Hysteresis
        # preserves the last credible rear crossing even as ego advances.
        if self.target is not None and self.target.k==k and self.lost:
            self.used=True
        seen={}
        for a in mem.tracks:
            if a.k!=k:continue
            seen[a]=self.streak.get(a,0)+1
            if self.used or seen[a]<4 or self.lost:continue
            (dx,dy),(vx,vy)=local(mem,x,a)
            if not (-.90<dx<.62 and abs(vx)<=.11 and .065<abs(vy)<.34 and dy*vy<0):continue
            tau=-dy/vy
            if 0<tau<12. and abs(dy)<2.4:
                self.target=a
                self.armed=k
        self.streak=seen
        if self.target is not None and self.target.k<k:self.lost=True
        if self.lost and not self.used:
            a=self.target
            (_,dy),(_,vy)=local(mem,x,a)
            valid=(a in mem.tracks and k-a.k<=20 and dy*vy<0 and 0<-dy/vy<12.)
            if not valid or self.ramp>=6 or (self.ramp and room<=.12):
                self.used=True
            elif room>.12 and (self.ramp or drive<0.):
                self.ramp+=1
                return pulse,self.ramp,room
        return pulse,0,room

def combine(arm,drive,pulse,ramp):
    assert arm in ('A','B','C','ref')
    w=.5 if arm=='C' else 1.
    if pulse and arm in ('A','C'):return drive+w*(1.-drive)
    if ramp and arm in ('B','C'):
        u=ramp/6.
        return drive+w*(max(drive,-1.+1.35*u*u*(3-2*u))-drive)
    return drive

def make(L,theta,gain,arm):
    q=old.make(L,theta,gain)
    reset,location=q.reset_noise,q.location
    def clear():
        reset()
        q.gate=Gate()
        q.probe_history=[]
    def act(h,n):
        mu=location(h,n)
        x=q.packet
        u=float(mu[0,0])
        drive=min(1.,max(-1.,u))
        pulse,ramp,room=q.gate.read(q.track.memory,x,drive)
        v=combine(arm,drive,pulse,ramp)
        q.probe_history.append((drive,v,pulse,ramp,room,corner_gap(x),q.gate.armed,q.gate.lost))
        if v==drive:return mu
        out=mu.clone()
        out[0,0]=v
        return out
    q.reset_noise=clear
    q.location=act
    return q
