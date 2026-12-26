"""Two causal crossing estimates inside a single actor. No simulator identities."""
import math
import numpy as np
import t939_escape as prior
from t939_escape import frozen,fore

class Pair(prior.Crossing):
    def read(self,q):
        super().read(q)
        x=q.packet.astype(float)
        now=(len(q.events)-1)*.2
        yaw=q.sensor.start-math.atan2(x[49],x[50])
        mat=np.array([[math.cos(yaw),math.sin(yaw)],[-math.sin(yaw),math.cos(yaw)]])
        ego=-10*x[51:53]@mat
        candidates={}
        for t,pos,v,err in self.tracks:
            age=now-t
            xy=(pos+age*v-ego)@mat.T
            u=v@mat.T
            if abs(u[1])<.07:continue
            tau=-xy[1]/u[1];cross=xy[0]+tau*u[0]
            if not (-2.<tau<12. and -2.3<cross<2.7):continue
            side=1 if u[1]<0 else -1
            rank=abs(cross-.09*max(0.,tau))+.035*age+.015*abs(tau)
            if side not in candidates or rank<candidates[side][0]:
                candidates[side]=(rank,cross,tau,age,err,u[0],abs(u[1]))
        if len(candidates)!=2:return None
        back,front=sorted(candidates,key=lambda s:candidates[s][1])
        _,b,tb,ab,eb,vb,sb=candidates[back]
        _,f,tf,af,ef,vf,sf=candidates[front]
        if f-b<.55 or abs(tb-tf)>6.:return None
        # Relative positions at axis crossing, times, velocity disagreement and track ages.
        uncertainty=lambda age,err:min(1.,(.025+err)*age)
        h=[(f+b)*.5,(f-b)*.5,tb/10,tf/10,vb/.2,vf/.2,max(ab,af)/10,
           uncertainty(ab,eb),uncertainty(af,ef),sb/.2,sf/.2,ab/10,af/10,
           (b-.10*max(tb,0)),(f-.10*max(tf,0))]
        return h,front

def head(T,weights=None):
    T.manual_seed(942)
    net=T.nn.Sequential(T.nn.Linear(15,24),T.nn.Tanh(),T.nn.Linear(24,16),T.nn.Tanh(),T.nn.Linear(16,2),T.nn.Tanh()).double()
    if weights is not None:
        with T.no_grad():
            for p,v in zip(net.parameters(),weights,strict=True):p.copy_(T.tensor(v,dtype=T.float64))
    return net

def make(L,theta,weights=None,probe=None,remember=True):
    q=frozen.make(L,theta);T=L.torch
    ctrl=head(T,weights) if weights is not None else None
    reset=q.reset_noise;prev=q.location
    def clear():
        reset();q.traces=[];q.pair=Pair(remember)
    def act(h,n):
        mu=prev(h,n);state=q.pair.read(q)
        q.traces.append(None if state is None else list(map(float,state[0])))
        if state is None or (probe is None and ctrl is None):return mu
        x,side=state
        action=np.asarray(probe) if probe is not None else ctrl(T.tensor(x,dtype=T.float64)).numpy()
        return .08*mu+T.as_tensor((action*[3.,.38*side])[None],dtype=mu.dtype)
    q.reset_noise=clear;q.location=act
    return q

def multi(a,cold=False):
    humans=a[:,7:13].reshape(-1,3,2)
    delta=humans[1:]-a[1:,None,:2]
    if cold:
        count=np.zeros(len(delta),int)
        for i in range(3):
            x,y=delta[:,i].T
            u,v=np.diff(humans[:,i],axis=0).T
            count+=((np.hypot(x,y)<1.5)&(x*u+y*v<0))
    else:
        count=((np.linalg.norm(delta,axis=2)<1.5)&((np.diff(humans,axis=0)*delta).sum(2)<0)).sum(1)
    return int((count>=2).sum())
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
