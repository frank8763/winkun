"""Causal crossing memory and paired episodic advantage regression inside one actor."""
import numpy as np
import math
import t935_frozen as frozen
import t928_forecast as fore

def head(T,weights=None):
    T.manual_seed(939)
    net=T.nn.Sequential(T.nn.Linear(8,24),T.nn.Tanh(),T.nn.Linear(24,16),T.nn.Tanh(),T.nn.Linear(16,2),T.nn.Tanh()).double()
    if weights is not None:
        with T.no_grad():
            for p,x in zip(net.parameters(),weights,strict=True):p.copy_(T.tensor(x,dtype=T.float64))
    return net

class Crossing:
    """Continue matched transverse tracks while the vehicle loses line of sight."""
    def __init__(self,remember):
        self.tracks=[]
        self.remember=remember
    def read(self,q):
        now=(len(q.events)-1)*.2
        x=q.packet.astype(float);yaw=q.sensor.start-math.atan2(x[49],x[50])
        mat=np.array([[math.cos(yaw),math.sin(yaw)],[-math.sin(yaw),math.cos(yaw)]])
        ego=-10*x[51:53]@mat
        old=[z for z in self.tracks if self.remember and now-z[0]<=10.]
        current=[]
        for pos,xy,vs,_ in q.events[-1]:
            v,u=(vs*.2).reshape(2,2)
            err=float(np.linalg.norm(v-u))
            if err>.06:continue
            world=v@mat
            old=[z for z in old if np.linalg.norm(z[1]+(now-z[0])*z[2]-pos)>.18+.035*(now-z[0])]
            if abs(v[1])<.08 or abs(v[0])>abs(v[1])*.85:continue
            tau=-xy[1]/v[1]
            if not -2.<tau<12.:continue
            current.append((now,pos,world,err))
        self.tracks=current+old
        options=[]
        for t,pos,v,err in self.tracks:
            age=now-t
            xy=(pos+age*v-ego)@mat.T;u=v@mat.T
            if abs(u[1])<.07:continue
            tau=-xy[1]/u[1];cross=xy[0]+tau*u[0]
            if not (-1.8<tau<10.5 and -.88<cross<.98+.135*max(0.,tau)):continue
            side=1. if u[1]<0 else -1.
            features=[np.tanh((cross-.55)/.65),np.tanh(xy[0]),abs(xy[1])/2.,tau/10.,
                      u[0]/.2,abs(u[1])/.2,age/10.,min(1.,(err+.025)*age)]
            options.append((abs(cross-.06*max(0.,tau))+.025*abs(tau)+.02*age,features,side))
        if options:return min(options,key=lambda a:a[0])[1:]
        return None

def make(L,theta,weights=None,probe=None,remember=True):
    q=frozen.make(L,theta);T=L.torch
    ctrl=head(T,weights) if weights is not None else None
    reset=q.reset_noise;prev=q.location
    def clear():
        reset();q.traces=[];q.crossing=Crossing(remember)
    def act(h,n):
        mu=prev(h,n);state=q.crossing.read(q)
        q.traces.append(None if state is None else list(map(float,state[0])))
        if state is None or (probe is None and ctrl is None):return mu
        x,side=state
        control=np.asarray(probe) if probe is not None else ctrl(T.tensor(x,dtype=T.float64)).numpy()
        # Bounded learned means, with an identical exploration/deployment interface.
        delta=T.as_tensor((control*[3.,.38*side])[None],dtype=mu.dtype)
        return .08*mu+delta
    q.reset_noise=clear;q.location=act
    return q

def fit(T,sets,guard):
    output={}
    for name,penalty in [('return',0.),('safe',1.)]:
        X=[];Y=[];W=[]
        for group in sets.values():
            score=np.array([v[0]-penalty*v[1] for v in group])
            probs=np.exp((score-score.max())/.22);probs/=probs.sum()
            for w,(_,_,choice,ctx) in zip(probs,group):
                for i,x in enumerate(ctx):
                    X.append(x);Y.append(choice);W.append(w*(.5/len(ctx)+.5*(i==0)))
        x,y,w=[T.tensor(m,dtype=T.float64) for m in (X,Y,W)]
        net=head(T);opt=T.optim.Adam(net.parameters(),lr=.008,foreach=False)
        for _ in range(120):
            guard();opt.zero_grad()
            loss=(((net(x)-y)**2).sum(1)*w).sum()/w.sum()
            loss.backward();opt.step()
        output[name]=dict(weights=fore.dump(net),loss=loss.item(),n=len(X))
    return output
