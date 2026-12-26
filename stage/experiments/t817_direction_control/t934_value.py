"""Two-output episodic action-value model and continuous actor. No value lookup at deployment."""
import numpy as np
import t932_frozen as prior

def network(T,weights=None,critic=False):
    T.manual_seed(9340+int(critic))
    net=T.nn.Sequential(T.nn.Linear(10 if critic else 8,24),T.nn.Tanh(),T.nn.Linear(24,16),T.nn.Tanh(),T.nn.Linear(16,2)).double()
    with T.no_grad():
        if weights is not None:
            for p,v in zip(net.parameters(),weights,strict=True):p.copy_(T.tensor(v,dtype=T.float64))
        elif not critic:
            net[-1].weight.zero_();net[-1].bias.zero_()
    return net
def dump(net):return [p.detach().numpy().tolist() for p in net.parameters()]
def make(L,theta,weights=None,offset=None):
    q=prior.make(L,theta);T=L.torch
    head=network(T,weights) if weights is not None else None
    reset=q.reset_noise;previous=q.location
    def clear():
        reset();q.context=[];q.extra=[]
    def act(h,n):
        mu=previous(h,n)
        values=q.pool[-1];x=None;shift=np.zeros(2)
        if values is not None:
            u,w,b,v,s=values
            xy=np.array([obj[1] for obj in q.events[-1]])
            d=np.linalg.norm(xy,axis=1)
            near=np.maximum(0,1-d/3)
            front=np.max(near*(xy[:,0]>.15));rear=np.max(near*(xy[:,0]<=.15))
            x=np.array([b,v,s,front,rear,min(len(xy),4)/4,q.risk[-1],np.tanh(u)],dtype=float)
            if offset is not None:choice=np.array(offset)
            elif head is not None:choice=np.tanh(head(T.from_numpy(x)).numpy())
            else:choice=np.zeros(2)
            shift=choice*np.array([1.45,.55])*q.risk[-1]
        q.context.append(None if x is None else x.tolist());q.extra.append(shift.tolist())
        return mu+T.as_tensor(shift[None],dtype=mu.dtype)
    q.reset_noise=clear;q.location=act
    return q
def labels(a,radii):
    # Recorded person circles against a fixed conservative rectangular footprint proxy.
    xy=a[:,7:13].reshape(-1,3,2)-a[:,None,:2]
    c=np.cos(a[:,2,None]);s=np.sin(a[:,2,None])
    dx=xy[:,:,0]*c+xy[:,:,1]*s;dy=xy[:,:,1]*c-xy[:,:,0]*s
    gap=np.hypot(np.maximum(0,abs(dx)-.55),np.maximum(0,abs(dy)-.39))-radii
    return float(gap.min())
def fit(T,examples,guard):
    x,z,y,w=[T.tensor(np.array(v),dtype=T.float64) for v in zip(*examples)]
    assert len(x)>40 and x.shape[1]==8
    model=network(T,critic=True);opt=T.optim.Adam(model.parameters(),lr=.009,foreach=False)
    for it in range(160):
        guard();opt.zero_grad()
        loss=((model(T.cat([x,z],1))-y).square().mean(1)*w).sum()/w.sum()
        loss.backward();opt.step()
    for p in model.parameters():p.requires_grad_(False)
    result=dict(critic=dump(model),training_mse=loss.item(),n=len(x))
    for arm,penalty in [('return',0.),('safety',1.5)]:
        net=network(T);opt=T.optim.Adam(net.parameters(),lr=.004,foreach=False)
        for _ in range(48):
            guard();opt.zero_grad();action=T.tanh(net(x));q=model(T.cat([x,action],1))
            objective=q[:,0]-penalty*q[:,1]-.40*action.square().sum(1)
            obj=-(w*objective).sum()/w.sum()
            obj.backward();opt.step()
        result[arm]=dump(net)
    return result
