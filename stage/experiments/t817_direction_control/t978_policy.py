"""Same recurrent policy and task. Compare total and remaining measured risk per decision."""
import math
import numpy as np
from t965_policy import (make,export,digest,Policy,forward,density,noise,RHO,SIGMA,
                         EPOCHS,check as base_check,advantages as episode_weights)

MODES=('reward','split','remaining')


def history(distances, n, cold=False):
    """Peak violation in the physical prefix strictly before applying each held command."""
    assert len(distances)>100*(n-1) and distances.shape[1]==2
    ix=np.arange(n)*100
    if cold:
        # Scalar scan by disjoint blocks, including reset and the decision frame.
        caps=[0.,0.];prefix=[];prev=0
        for stop in ix:
            for j in range(2):
                near=float(min(distances[prev:stop+1,j]))
                caps[j]=max(caps[j],1-max(0.,near)/.10)
            prefix.append(caps.copy());prev=stop+1
        return prefix
    return np.maximum.accumulate(np.clip(1-np.maximum(distances,0.)/.10,0.,1.),axis=0)[ix].tolist()


def weights(rows,mode,n,cold=False):
    assert mode in MODES and len(rows)==64
    if mode!='remaining':
        return np.broadcast_to(episode_weights(rows,mode,cold),(n,64)).copy()
    final=np.asarray([r['costs'] for r in rows])
    remaining=np.zeros((n,64,2))
    for j,r in enumerate(rows):
        m=r['decisions'];prefix=np.array(r['prefix'])
        assert prefix.shape==(m,2) and np.all(np.diff(prefix,axis=0)>=0)
        assert np.all(prefix<=final[j]) and np.all(prefix>=0)
        remaining[:m,j]=final[j]-prefix
    assert not remaining.min()<0
    ix=np.arange(64);pair=ix^16
    coeff=.5+(final[ix^32]+final[ix^48])/2
    task=np.asarray([r['reward'] for r in rows])
    u=task[None,:]-np.sum(remaining*coeff,axis=2)
    w=u-u[:,pair]
    if cold:
        # Rebuild directly from pairs, with no credit past a partner's end.
        def score(i,t,k):
            r=rows[i]
            if t>=r['decisions']:return 0.
            return r['costs'][k]-r['prefix'][t][k]
        for i,r in enumerate(rows):
            j=i+16 if (i//16)%2==0 else i-16
            others=[k for k in range(i%16,64,16) if k not in [i,j]]
            for t in range(r['decisions']):
                alt=r['reward']-rows[j]['reward']
                for k in (0,1):
                    factor=.5+sum(rows[l]['costs'][k] for l in others)/2
                    alt-=factor*(score(i,t,k)-score(j,t,k))
                assert abs(alt-w[t,i])<1e-12
    assert np.array_equal(w,-w[:,pair]) and np.isfinite(w).all()
    return w


def check(T):
    base=base_check(T)
    d=np.ones((206,2));d[100,0]=.06;d[101,1]=.025;d[201,0]=0.
    h=history(d,3);assert h==history(d,3,True)
    np.testing.assert_allclose(h,[[0,0],[.4,0],[.4,.75]],atol=1e-12,rtol=0)
    d[101:]=0.
    assert history(d,3)[:2]==h[:2]
    rows=[dict(decisions=3,reward=1.,costs=[.4,.75],prefix=h) for _ in range(64)]
    rows[16]=dict(decisions=1,reward=-1.,costs=[1.,0.],prefix=[[0.,0.]])
    w=weights(rows,'remaining',3,True);u=weights(rows,'split',3,True)
    np.testing.assert_allclose(w[0],u[0],atol=1e-12,rtol=0)
    assert w[2,0]==2. and w[1,0]<2. and u[2,0]!=2.
    return dict(**base,paired_tail=True,causal_prefix=True,interior_minimum=True)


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
        coeff=weights(summary,name,n)
        if cold:np.testing.assert_allclose(coeff,weights(summary,name,n,True),atol=1.e-12,rtol=0)
        a=T.tensor(coeff,dtype=T.float64)[mask]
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
            if not k:first_gradient=T.cat([w.grad.flatten() for w in m.parameters()]).detach().tolist()
            norm=float(T.nn.utils.clip_grad_norm_(m.parameters(),.5,error_if_nonfinite=True))
            opt.step()
            logs.append(dict(epoch=k+1,loss=float(loss.detach()),norm=norm,grads=grads,head_norms=heads,
                clipped=float(((ratio.detach()-1).abs()>.2).double().mean())))
        state=export(m)
        assert all(start[k]!=state[k] for k in state)
        output[name]=dict(advantages=a.tolist(),first_gradient=first_gradient,state=state,sha=digest(state),updates=logs,changed_tensors=len(state))
    return output
