"""Extra checked track for fast movers. Slow branch remains byte-for-byte unchanged."""
import math
import numpy as np
import t917_risk as old
import t928_forecast as fore
import t935_frozen as frozen

class Extended(old.Risk):
    def __init__(self):
        super().__init__();self.past=[];self.fast=[];self.high=0.
    def __call__(self,x):
        slow=super().__call__(x);self.fast=[]
        h=self.start-math.atan2(x[49],x[50])
        mat=np.array([[math.cos(h),math.sin(h)],[-math.sin(h),math.cos(h)]])
        ego=-10*np.asarray(x[51:53],float)@mat
        now=self.hist[-1];self.past=(self.past+[now])[-5:]
        self.high*=.90
        if len(self.past)==5:
            for pos,r in now:
                matches=[]
                for k in [4,2]:
                    options=[(pos-b)/(.2*k) for b,s in self.past[-1-k] if abs(s-r)<.015]
                    if len(options)!=1:break
                    matches.append(options[0])
                if len(matches)!=2:continue
                v,u=matches
                if not .38<np.linalg.norm(v)<=2. or np.linalg.norm(v-u)>.08:continue
                offset=pos-ego
                if offset@v>=-.003:continue
                self.fast.append((pos,offset@mat.T,np.r_[v@mat.T,u@mat.T]/.2,mat))
                rel=v+.12*ego/max(np.linalg.norm(ego),.1)
                tau=float(np.clip(-offset@rel/(rel@rel+1e-10),0.,6.))
                miss=np.linalg.norm(offset+tau*rel)
                self.high=max(self.high,min(1.,max(0.,(r+1.03-miss)/.36)))
        return max(slow,self.high)
class History(fore.History):
    def read(self,q):return super().read(q)+q.sensor.fast
def make(L,theta):
    q=frozen.make(L,theta);reset=q.reset_noise
    def clear():
        reset();q.sensor=Extended();q.track=History()
    q.reset_noise=clear
    return q
