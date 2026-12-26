"""Learned lidar-arc displacement and a stochastic, once-per-encounter neural policy."""
import numpy as np
import math
import t922_memory as mem

H=np.array([2.,4.,6.])
def network(T,kind,weights=None):
    T.manual_seed(928 if kind=='pred' else 929)
    a,b,c=(4,24,6) if kind=='pred' else (8,12,2)
    net=T.nn.Sequential(T.nn.Linear(a,b),T.nn.Tanh(),T.nn.Linear(b,b),T.nn.Tanh(),T.nn.Linear(b,c)).double()
    with T.no_grad():
        if weights is None and kind!='pred':
            net[-1].weight.mul_(.05);net[-1].bias.zero_()
        elif weights is not None:
            for p,v in zip(net.parameters(),weights,strict=True):p.copy_(T.tensor(v,dtype=T.float64))
    return net

def dump(net):return [p.detach().numpy().tolist() for p in net.parameters()]

def fit(T,X,Y,guard):
    net=network(T,'pred')
    x=T.tensor(np.array(X),dtype=T.float64);y=T.tensor(np.array(Y),dtype=T.float64)
    assert x.shape[1]==4 and y.shape==(len(X),6) and len(X)>50
    opt=T.optim.Adam(net.parameters(),lr=.009,foreach=False)
    for _ in range(180):
        guard();opt.zero_grad();loss=(net(x)-y).square().mean();loss.backward();opt.step()
    return dict(weights=dump(net),n=len(X),mse=loss.item())

class History:
    def __init__(self):
        self.h=[]

    def read(self,q):
        x=q.packet.astype(float)
        h=q.sensor.start-math.atan2(x[49],x[50])
        mat=np.array([[math.cos(h),math.sin(h)],[-math.sin(h),math.cos(h)]])
        ego=-10*x[51:53]@mat
        now=q.sensor.hist[-1];self.h.append(now)
        if len(self.h)<5:return []
        self.h=self.h[-5:]
        found=[]
        for pos,r in now:
            vs=[]
            for k in (4,2):
                cand=[pos-b for b,s in self.h[-k-1] if abs(s-r)<.015]
                if not cand:break
                vel=min(cand,key=np.linalg.norm)/(.2*k)
                if np.linalg.norm(vel)>.38:break
                vs.extend((vel@mat.T)/.2)
            if len(vs)==4 and np.linalg.norm(vs[:2])>.15:
                found.append((pos,(pos-ego)@mat.T,np.array(vs),mat))
        return found

def examples(q,z,a):
    # Only after recording. No center, identity or pose goes back to the controller.
    for i,obs in enumerate(q.events):
        if not obs or 100*i+3000>len(a):continue
        centers=a[100*i-1,7:13].reshape(3,2)
        for pos,rel,x,mat in obs:
            dist=np.linalg.norm(centers-z['goal']-pos,axis=1)
            j=int(dist.argmin())
            if dist[j]>.015:continue
            future=a[100*i+np.array([1000,2000,3000])-1,7+2*j:9+2*j]
            yield x,((future-centers[j])@mat.T).ravel()

def make(L,cal,arm):
    q=mem.make(L,cal['theta']);T=L.torch
    prev=q.location;reset=q.reset_noise
    if arm!='D':
        actor=network(T,'act',cal['actor'])
        if arm=='NN':pred=network(T,'pred',cal['forecast'])
    def clear():
        reset();q.track=History();q.events=[];q.choice=None;q.shift=np.zeros(2);q.deltas=[]
    def act(h,n):
        mu=prev(h,n);obs=q.track.read(q);q.events.append(obs)
        if arm=='D':return mu
        risk=q.risk[-1]
        if risk>=.10 and obs and q.choice is None:
            options=[]
            for _,rel,v,_ in obs:
                if arm=='NN':moves=pred(T.from_numpy(v)).numpy().reshape(3,2)
                elif arm=='CV':moves=H[:,None]*.2*v[:2]
                else:moves=np.zeros((3,2))
                path=rel+moves
                options.append((np.linalg.norm(path,axis=1).min(),np.r_[rel,path.ravel()]))
            feat=min(options,key=lambda p:p[0])[1]
            feat[1::2]*=1 if feat[1]>=0 else -1
            q.choice=np.tanh(feat/1.5).tolist()
            raw=actor(T.tensor(q.choice,dtype=T.float64)).numpy()+np.array(cal['noise'])
            q.shift=np.array([3.2,.32])*np.tanh(raw)
        delta=q.shift*risk;q.deltas.append(delta.copy())
        return mu+T.as_tensor(delta[None],dtype=mu.dtype)
    q.reset_noise=clear;q.location=act
    return q

def optimize(T,weights,rows,lam,sigma,rate):
    # REINFORCE with antithetic episode samples and a shared task baseline.
    net=network(T,'act',weights)
    costs=[int(v['outcome'] in ('collision','boundary')) for v in rows]
    lam=max(0.,lam+sum(costs)/len(rows)-1/24)
    def score(row):
        return dict(arrival=1.,collision=-1.-lam,boundary=-1.-lam,timeout=-.5)[row['outcome']]-.1*row['steps']/22000
    loss=0.;count=0
    for m,b in zip(rows[::2],rows[1::2],strict=True):
        assert m['key']==b['key'] and m['choice']==b['choice'] and np.array_equal(-np.array(m['cal']['noise']),b['cal']['noise'])
        if b['choice'] is None:continue
        mu=net(T.tensor(b['choice'],dtype=T.float64))
        eps=T.tensor(b['cal']['noise'],dtype=T.float64)
        loss=loss-(score(b)-score(m))*(mu@eps)/(len(rows)*sigma**2)
        count+=1
    assert count>0
    loss.backward()
    norm=math.sqrt(sum(p.grad.square().sum().item() for p in net.parameters()))
    with T.no_grad():
        for p in net.parameters():p.add_(p.grad,alpha=-rate/max(.1,norm))
    return dict(actor=dump(net),dual=lam,grad=norm,active=count)
