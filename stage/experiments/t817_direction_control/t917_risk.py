"""A causal feature inside the T895 actor. No simulator state in the readout."""
import numpy as np
import t905_panel as t
import math
ANG=np.linspace(-.75*np.pi,.75*np.pi,48,dtype='f4').astype('f8')
UV=np.stack((np.cos(ANG),np.sin(ANG)),axis=1)
class Risk:
    def __init__(self):
        self.hist=[]
        self.value=0.
    def __call__(self,x):
        x=np.asarray(x,dtype='f8')
        r=x[:48]*6
        # Goal-fixed coordinates. The first axis points from the initial pose to the goal.
        if not self.hist:self.start=math.atan2(x[49],x[50])
        h=self.start-math.atan2(x[49],x[50])
        mat=np.array([[math.cos(h),math.sin(h)],[-math.sin(h),math.cos(h)]])
        ego=-10*x[51:53]@mat
        objects=[]
        idx=np.flatnonzero(r<4.7)
        if len(idx):
            for g in np.split(idx,np.flatnonzero((np.diff(idx)>1)|(abs(np.diff(r[idx]))>.38))+1):
                if not 3<=len(g)<=35:continue
                pts=UV[g]*r[g,None]
                m=pts.mean(0);a=pts-m
                v=(a*a).sum(1)
                center=np.linalg.lstsq(2*a,v-v.mean(),rcond=None)[0]
                rad=np.linalg.norm(a-center,axis=1);size=float(rad.mean())
                if not (.13<size<.60 and np.ptp(rad) <.012) or np.dot(center,m)<=0:continue
                objects.append((ego+(m+center+[.48,0.])@mat,size))
        value=0.
        if len(self.hist)==4:
            old=self.hist.pop(0)
            forward=-ego/max(np.linalg.norm(ego),.10)
            for pos,size in objects:
                for before,radius in old:
                    if abs(radius-size)>.018:continue
                    vel=(pos-before)/.8
                    if not .055<np.linalg.norm(vel)<.32:continue
                    offset=pos-ego
                    # Measure only inward motion, with a release after the crossing.
                    if np.dot(offset,vel)>=-.003:continue
                    rel=vel-.12*forward
                    tau=float(np.clip(-offset@rel/(rel@rel+1e-10),0,6))
                    miss=float(np.linalg.norm(offset+tau*rel))
                    value=max(value,min(1.,max(0.,(size+1.03-miss)/.36)))
        self.hist.append(objects)
        self.value=max(value,self.value*.90)
        return self.value

def make(L,theta):
    q=t.eq.restored_model(L,'initial')
    assert q.phash()==t.read(t.side.DESIGN)['policy']
    previous=q.location
    step=q.step
    def capture(x,h):
        q.packet=x[0].numpy().copy()
        return step(x,h)
    q.step=capture
    orig=q.reset_noise
    q.risk=[]
    def reset():
        orig();q.sensor=Risk();q.risk.clear()
    def location(h,n):
        mu=previous(h,n)
        x=q.packet
        risk=q.sensor(x);q.risk.append(risk)
        return mu-L.torch.tensor([[theta*risk,0.]],dtype=mu.dtype)
    q.reset_noise=reset;q.location=location
    return q
