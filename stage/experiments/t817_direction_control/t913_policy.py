"""T913. Frozen T895 with a trainable, causal two-action residual and offline-only critics."""
import numpy as np
import t905_panel as t
ARMS=('ppo','history','safe','history_safe')
def features(x,past):
    # Compute independent rays in metres, then six sector minima in units of 6 m.
    z=np.asarray(x,dtype='f8')
    a=z[:48].reshape(6,8).min(1)
    d=np.zeros(6) if not past else np.clip((past[0]-a)*6/(.2*len(past)),-1.,1.)
    past.append(a)
    if len(past)>5:past.pop(0)
    return np.r_[1.,1.-a,z[96:98],z[117:119],d]

def design(f,history):
    y=f.copy()
    if not history:y[...,11:]=0
    return y

def representation(f,arm,w):
    active='history' in arm
    z=design(f,active)
    p=1/(1+np.exp(-np.clip(z@w['risk_history'],-30,30))) if active else np.zeros(z.shape[:-1])
    return np.concatenate([z,np.asarray(p)[...,None]],axis=-1)

def make(L,arm,w):
    q=t.eq.restored_model(L,'initial')
    assert q.phash()==t.read(t.side.DESIGN)['policy']
    if arm=='T895':return q
    prior=q.location
    orig=q.reset_noise
    memory=[]
    def reset():
        orig()
        memory.clear()
    def loc(h,n):
        ref=prior(h,n)
        x=(n*q.scale+q.mean)[0].numpy()
        z=representation(features(x,memory),arm,w)
        return ref+L.torch.from_numpy((z@w[arm])[None])
    q.reset_noise=reset
    q.location=loc
    return q

def dataset(z,cold):
    states=z['states']
    if cold:
        s=states.astype('f8')
        a=np.min(s[:,:48].reshape(len(s),6,8),axis=2)
        j=np.arange(len(s))
        d=np.maximum(0,j-5)
        slope=np.clip((a[d]-a)*6/(np.maximum(1,j-d)[:,None]*.2),-1,1)
        f=np.c_[np.ones(len(s)),1-a,s[:,96:98],s[:,117:119],slope]
        remain=np.cumsum(z['counts'][::-1])[::-1]
    else:
        past=[]
        f=np.stack([features(x,past) for x in states])
        remain=z['counts'].sum()-np.r_[0,z['counts'].cumsum()[:-1]]
    hit,arrive,timeout,bound=map(bool,z['flags'])
    assert not bound and (hit or arrive or timeout)
    # Absorbing arrival makes all future contacts impossible. Timeout is censored.
    mask=(remain>=1500)|hit|arrive
    y=(remain<=1500)&hit
    dist=np.linalg.norm(np.vstack([z['poses'],z['last_pose']])[:,:2]-z['goal'],axis=1)
    reward=-np.diff(dist)
    reward[-1]+=-1. if hit else (1. if arrive else -.5)
    for j in range(len(reward)-2,-1,-1):reward[j]+=.99*reward[j+1]
    return f,mask,y.astype('f8'),reward,np.full(len(f),float(hit))

def metrics(rows,w,cold=False):
    ds=[dataset(z,cold) for z in rows]
    f,m,y=[np.concatenate([d[k] for d in ds]) for k in (0,1,2)]
    result=dict(valid=int(m.sum()),positive=int(y[m].sum()),excluded=int((~m).sum()))
    for h,label in [(False,'frame'),(True,'history')]:
        p=1/(1+np.exp(-np.clip(design(f[m],h)@w['risk_'+label],-30,30)))
        result[label]=float(np.mean((p-y[m])**2)) if m.any() else None
    return result

def fit(L,rows,guard,cold=False):
    torch=L.torch
    ds=[dataset(z,cold) for z in rows]
    f,m,y,r,c=[np.concatenate([d[k] for d in ds]) for k in range(5)]
    assert 0<y[m].sum()<m.sum()
    def tensor(a):return torch.as_tensor(a,dtype=torch.float64)
    def solve(x,y,logistic=False):
        k=torch.zeros(x.shape[1],dtype=torch.float64,requires_grad=True)
        opt=torch.optim.Adam([k],lr=.03 if logistic else .01,foreach=False,fused=False)
        for _ in range(40 if logistic else 16):
            guard()
            opt.zero_grad(set_to_none=True)
            v=x@k
            loss=torch.nn.functional.binary_cross_entropy_with_logits(v,y) if logistic else (v-y).square().mean()
            loss.backward()
            opt.step()
        return k.detach()
    w={};details={}
    for h,key in [(False,'frame'),(True,'history')]:
        w['risk_'+key]=solve(tensor(design(f[m],h)),tensor(y[m]),True).numpy()
    loc,raw=[tensor(np.concatenate([z[k] for z in rows])) for k in ('location','raw')]
    rates=[int(z['flags'][0]) for z in rows]
    rate=sum(rates)/len(rows)
    old=L.density(loc,raw)
    for arm in ARMS:
        x=tensor(representation(f,arm,w))
        vr=solve(x,tensor(r));vc=solve(x,tensor(c))
        w['value_'+arm]=vr.numpy();w['cost_'+arm]=vc.numpy()
        ar=tensor(r)-x@vr;ac=tensor(c)-x@vc
        mult=max(0.,.5*(rate-1/24)) if 'safe' in arm else 0.
        theta=torch.zeros((x.shape[1],2),dtype=torch.float64,requires_grad=True)
        opt=torch.optim.Adam([theta],lr=.001,foreach=False,fused=False)
        norms=[]
        for epoch in range(4):
            guard()
            opt.zero_grad(set_to_none=True)
            mu=loc+x@theta
            ratio=(L.density(mu,raw)-old).exp()
            if not epoch:assert (ratio==1).all()
            if cold:
                alt=(((raw-loc).square()-(raw-mu).square()).sum(-1)/(.05**2*2)).exp()
                assert torch.allclose(ratio,alt,atol=1e-11,rtol=1e-11)
            clipped=ratio.clamp(.8,1.2)
            loss=(-torch.minimum(ratio*ar,clipped*ar)+mult*torch.maximum(ratio*ac,clipped*ac)).mean()
            loss.backward()
            norms.append(float(torch.nn.utils.clip_grad_norm_([theta],1.,error_if_nonfinite=True)))
            opt.step()
        w[arm]=theta.detach().numpy()
        details[arm]=dict(multiplier=mult,norms=norms,cost_var=float(ac.var()),rms_action_change=float(((x@theta.detach())**2).mean().sqrt()))
    details['cost_effect']=float(np.linalg.norm(w['history_safe']-w['history']))
    details['rate']=rate
    details['train_brier']=metrics(rows,w,cold)
    assert all(np.isfinite(v).all() for v in w.values())
    return w,details
