"""Uncertain occluded motion and paired, learned commitment inside one frozen actor."""
import math
import numpy as np
import t950_tracking as tr
from t917_learn import read, fixed

FIT=fixed.RUNS/'t952_trial/fit/RESULT.json'

def padding(q,k):
    age=.2*(k-q.k)
    if age==0 and q.width>=3:return 0.
    v=[(b-a)/(.2*(j-i)) for (i,a),(j,b) in zip(q.hist,q.hist[1:])]
    err=max((tr.norm(u-q.vel) for u in v),default=0.)
    # Short arcs constrain the centre only weakly. Cap growth to bound false alarms.
    return min(.105,age*(.018+min(.055,err))+.009*(q.width<3))

def features(states):
    mem=tr.Memory()
    result=[]
    for x in states:
        ego,rot=mem.read(x)
        candidates=[(q.k,q.pos,q.vel,q.r+padding(q,mem.k)) for q in mem.tracks if q.hits>=2]
        result.append(tr.old.summarize(candidates,mem.k,ego,rot,x.astype(float)))
    return np.array(result)

def pair(mem,x):
    c,s=math.cos(mem.yaw),math.sin(mem.yaw)
    rot=np.array([[c,s],[-s,c]])
    rear=[];front=[]
    for a in mem.tracks:
        if a.hits<4 or mem.k-a.k>20:continue
        dx,dy=a.at(mem.k)@rot.T+10*x[51:53].astype(float)
        vx,vy=a.vel@rot.T
        if not .065<abs(vy)<.34 or abs(vx)>.11 or dy*vy>=0:continue
        crossing=-dy/vy
        if crossing>15.:continue
        radius=a.r+padding(a,mem.k)
        entry=max(0.,(abs(dy)-radius-.305)/abs(vy))
        # Longitudinal clearance at the near edge of the predicted crossing.
        edge=dx+vx*entry
        if -.90<dx<.62 and edge+.43+radius>-.04 and abs(dy)<2.4:
            rear.append((entry,dy,edge+.43+radius))
        if .60<dx<3.1:
            front.append((entry,dy,min(dx,edge)-.43-radius))
    if not rear or not front:return 0.,0.
    a,side,need=min(rear)
    b,other,room=min(front,key=lambda e:e[2])
    if side*other>=0 or need<=.015:return 0.,0.
    # Ease back to the learned yield policy as longitudinal room disappears.
    free=min(1.,max(0.,(room-.105)/.16))
    urgency=min(1.,max(0.,(need+.29-.095*a)/.19))
    return free*urgency, -math.copysign(1.,side)

def make(L,theta,gain=None):
    if gain is None:gain=read(FIT)['gain']
    assert 0.<=gain[0]<=1. and abs(gain[1])<=.35
    q=tr.make(L,theta)
    previous,reset=q.location,q.reset_noise
    def clear():
        reset()
        q.commit=[]
        q.tight=True
    def act(h,n):
        mu=previous(h,n)
        x=q.packet
        mem=q.track.memory
        k=mem.k
        assert k==len(q.commit)
        q.tight=bool(q.tight and 6*float(min(x[8:40]))<math.hypot(.43,.395000001))
        w,side=pair(mem,x)
        q.commit.append((w,side,q.tight))
        if q.tight:
            # Settle front steering before loading the drive. Same actuator limits.
            out=mu.clone()
            out[0,1]=L.torch.sign(mu[0,1])
            if k<3:out[0,0]=-1.
            elif k<9:out[0,0]=.48
            return out
        if not w:return mu
        out=mu.clone()
        alpha=w*gain[0]
        out[0,0]=(1-alpha)*mu[0,0]+alpha*max(1.,float(mu[0,0]))
        out[0,1]=(1-alpha)*mu[0,1]+alpha*side*gain[1]
        return out
    q.reset_noise=clear
    q.location=act
    return q

def synthetic():
    m=tr.Memory()
    for k in range(6):
        m.associate(k,[(np.array([.22,-1.9+.033*k]),.24),
                       (np.array([1.9,1.95-.038*k]),.24)],[],np.zeros(2))
    m.k=5
    a=m.tracks[0]
    assert abs(padding(a,5))==0 and 0<padding(a,8)<padding(a,15)<=.105
    w,s=pair(m,np.zeros(120))
    assert w>.9 and s==1.
    m.tracks.pop()
    assert pair(m,np.zeros(120))==(0.,0.)
    return dict(**tr.synthetic(),uncertainty=True,opposing=True,single=False)
