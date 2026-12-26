"""One raw-sensor recurrent Actor and matched single-batch clipped policy gradients."""
import hashlib,math
import numpy as np
SEED=965
RHO=.84
SIGMA=(.40,.31)
EPOCHS=6
MODES=('reward','pooled','split')
def make(T,state=None):
    T.set_num_threads(1);T.use_deterministic_algorithms(True);T.manual_seed(SEED)
    class Actor(T.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder=T.nn.Sequential(T.nn.Linear(59,32),T.nn.Tanh())
            self.memory=T.nn.GRUCell(32,24)
            self.head=T.nn.Linear(24,2)
            with T.no_grad():
                self.head.weight.mul_(.10)
                self.head.bias.copy_(T.tensor([.68,0.]))
        def forward(self,x,h=None):
            y=T.cat([1.-x[:,:48],x[:,48:57],x[:,117:119]],-1)
            h=self.memory(self.encoder(y),h)
            return self.head(h),h
    m=Actor().double()
    if state is not None:
        m.load_state_dict({k:T.tensor(v,dtype=T.float64) for k,v in state.items()},strict=True)
    return m
def export(net):
    return {k:x.detach().numpy().tolist() for k,x in net.state_dict().items()}
def digest(state):
    h=hashlib.sha256()
    for k,x in sorted(state.items()):h.update(k.encode());h.update(np.asarray(x,dtype='<f8').tobytes())
    return h.hexdigest()
def noise(seed,n):
    z=np.zeros((n,2)) if seed is None else np.random.default_rng(seed).standard_normal((n,2))
    for j in range(1,n):z[j]=RHO*z[j-1]+math.sqrt(1-RHO**2)*z[j]
    return z*SIGMA
class Policy:
    def __init__(self,T,state,seed,maximum):
        self.T=T;self.net=make(T,state).eval()
        self.eps=noise(seed,maximum);self.h=None;self.means=[];self.draws=[]
    def step(self,x):
        with self.T.no_grad():
            mu,self.h=self.net(self.T.tensor(x[None],dtype=self.T.float64),self.h)
        a=mu[0].numpy().copy();raw=a+self.eps[len(self.draws)]
        self.means.append(a);self.draws.append(raw)
        return np.tanh(raw).astype('f4')
def density(T,mu,draw):
    z=(draw-mu)/mu.new_tensor(SIGMA)
    innovation=T.cat([z[:1],(z[1:]-RHO*z[:-1])/math.sqrt(1-RHO**2)],dim=0)
    result=-.5*innovation.square().sum(-1)-math.log(2*math.pi*SIGMA[0]*SIGMA[1])
    pad=T.zeros_like(result);pad[1:]=-math.log(1-RHO**2)
    return result+pad
def forward(T,m,x):
    h=None;out=[]
    for s in x:
        mu,h=m(s,h);out.append(mu)
    return T.stack(out)
def check(T):
    m=make(T);saved=export(m);assert saved==export(make(T,saved))
    x=T.linspace(-.3,.9,8*120,dtype=T.float64).reshape(8,1,120)
    y=forward(T,m,x);x2=x.clone();x2[5:]*=0
    assert T.equal(y[:5],forward(T,m,x2)[:5]) and T.equal(y,forward(T,m,x))
    eps=noise(SEED,8);raw=y.detach()+T.tensor(eps[:,None])
    log=density(T,y,raw)
    rng=np.random.default_rng(SEED)
    for i,v in enumerate(rng.normal(size=(8,2))):
        assert abs(log[i].item()+sum(v*v)*.5+math.log(2*math.pi*SIGMA[0]*SIGMA[1]*(1-RHO**2 if i else 1)))<1.e-10
    (-log.sum()).backward()
    grads={k:float(w.grad.norm()) for k,w in m.named_parameters()}
    assert all(v>0 and math.isfinite(v) for v in grads.values()) and export(m)==saved
    def trace(states):
        q=Policy(T,saved,SEED,8)
        return np.asarray([q.step(a[0].numpy()) for a in states])
    assert np.array_equal(trace(x),trace(x)) and np.all(abs(trace(x))<=1)
    return dict(seed=SEED,shape=sum(v.numel() for v in m.parameters()),gradients=grads,
        policy=digest(saved),causal=True,reset=True,ar_density=True,synthetic_only=True)
def advantages(summary,mode,cold=False):
    a=np.array([[r['reward'],*r['costs']] for r in summary]).reshape(4,16,3)
    out=np.empty((4,16))
    for j in range(4):
        for i in range(16):
            u,v=a[j,i],a[j^1,i]
            # The other pair estimates conditional risk independently of u,v.
            m,n=a[j^2,i,1:],a[j^3,i,1:]
            if cold:
                f,b=(m[0]+n[0])*.5,(m[1]+n[1])*.5
                if mode=='pooled':f=b=(f+b)*.5
                diff=u[0]-v[0]
                if mode!='reward':diff-=(.5+f)*(u[1]-v[1])+(.5+b)*(u[2]-v[2])
                out[j,i]=diff
            else:
                mult=(m+n)*.5
                if mode=='pooled':mult[:]=mult.mean()
                out[j,i]=u[0]-v[0]-(0. if mode=='reward' else (u[1:]-v[1:])@(.5+mult))
    assert np.allclose(out[::2],-out[1::2],rtol=0,atol=1e-12)
    return out.flatten()
def train(T,traces,summary,guard,cold=False):
    assert len(traces)==len(summary)==64
    n=max(len(z[0]) for z in traces)
    x=np.zeros((n,64,120));draw=np.zeros((n,64,2));old=np.zeros_like(draw);mask=np.zeros((n,64),bool)
    for j,(states,mu,latent) in enumerate(traces):
        k=len(states);x[:k,j]=states;draw[:k,j]=latent;old[:k,j]=mu;mask[:k,j]=True
    x,draw,old,mask=map(T.from_numpy,(x,draw,old,mask))
    base=density(T,old,draw).detach()
    output={}
    for name in MODES:
        m=make(T);start=export(m)
        opt=T.optim.Adam(m.parameters(),lr=.002,foreach=False)
        coeff=advantages(summary,name)
        if cold:np.testing.assert_allclose(coeff,advantages(summary,name,True),atol=1.e-12,rtol=0)
        a=T.tensor(coeff,dtype=T.float64)[None,:].expand_as(mask)[mask]
        logs=[]
        for k in range(EPOCHS):
            guard();opt.zero_grad(set_to_none=True)
            mu=forward(T,m,x);ratio=(density(T,mu,draw)-base)[mask].exp()
            if not k:assert (ratio.detach()-1).abs().max().item()<1.e-10
            loss=-T.minimum(ratio*a,ratio.clamp(.8,1.2)*a).sum()/(64*84)
            loss.backward()
            grads={key:float(T.sqrt(sum(w.grad.square().sum() for w in mod.parameters()))) for key,mod in
                [('encoder',m.encoder),('memory',m.memory),('commands',m.head)]}
            heads=m.head.weight.grad.norm(dim=1).tolist()
            assert all(v>0 and math.isfinite(v) for v in [*grads.values(),*heads])
            norm=float(T.nn.utils.clip_grad_norm_(m.parameters(),.5,error_if_nonfinite=True))
            opt.step()
            logs.append(dict(epoch=k+1,loss=float(loss.detach()),norm=norm,grads=grads,head_norms=heads,
                clipped=float(((ratio.detach()-1).abs()>.2).double().mean())))
        state=export(m)
        assert all(start[k]!=state[k] for k in state)
        output[name]=dict(state=state,sha=digest(state),updates=logs,changed_tensors=len(state))
    return output
