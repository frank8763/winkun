"""Cross-fitted, local action contrasts for independent draws. No Adam or native steps."""
import numpy as np
import math
import t980_effect as p
ARMS=['zero','pooled','current','history']
S=np.array(p.SCALE)
def pack(data):
    return np.concatenate([1.-data[:,:,:48],data[:,:,48:57],data[:,:,117:119]],axis=2)
def fit(x,actions,y,cold=False):
    """Vector-valued kernel ridge. Each observed pair is one linear measurement."""
    out=np.full((4,48,2),np.nan);out[0]=0.;proof=[]
    for fold in range(6):
        test=np.arange(8*fold,8*fold+8);tr=np.setdiff1d(np.arange(48),test)
        assert len(tr)==40 and len(test)==8 and not set(tr)&set(test)
        h=np.repeat(tr,2);a=actions[tr].reshape(-1,2);b=y[tr].ravel()
        for m in [1,2,3]:
            if m==1:
                kernel=np.ones((48,48));med=None
            else:
                z=x[:,-1,:] if m==2 else x.reshape(48,-1)
                if not cold:
                    dist=((z[:,None]-z[None,:])**2).sum(-1)
                else:
                    dist=np.array([[math.dist(v,w)**2 for w in z] for v in z])
                med=float(np.median(dist[tr[:,None],tr][np.triu_indices(40,1)]));assert med>0
                kernel=1.+np.exp(-dist/(2*med))
            mat=kernel[h[:,None],h]*(a@a.T)+.1*np.eye(80)
            if not cold:v=np.linalg.solve(mat,b)
            else:
                lower=np.linalg.cholesky(mat)
                v=np.linalg.solve(lower.T,np.linalg.solve(lower,b))
            assert np.max(abs(mat@v-b))<1.e-10
            out[m,test]=(kernel[test[:,None],h]*v)@a
            proof.append(dict(fold=fold,model=ARMS[m],test=test.tolist(),train=tr.tolist(),width=med))
    assert np.isfinite(out).all()
    return out,proof
def gradients(x,latent,y,slope,params,cold,guard):
    import torch as T
    from t965_policy import make,export,digest,forward
    from actor_local_risk import local_risk_penalty
    T.set_num_threads(1);T.use_deterministic_algorithms(True)
    actor=make(T,params);assert digest(export(actor))==p.STATE
    # J_i J_i^T gives the squared norm in the deployed Actor's parameter space.
    gram=[];mu=[];truth=[]
    class Frozen(T.nn.Module):
        def __init__(self,h,b):
            super().__init__();self.h=h;self.b=b
        def forward(self,h,a):
            assert T.equal(self.h,h)
            return a@self.b
    for i in range(48):
        guard()
        hist=T.tensor(x[i,:,None,:],dtype=T.float64)
        m=forward(T,actor,hist)[-1][0]
        mu.append(m.detach().numpy())
        jac=T.stack([T.cat([u.flatten() for u in T.autograd.grad(m[j],tuple(actor.parameters()),retain_graph=True)]) for j in range(2)])
        assert jac.shape==(2,6146) and T.isfinite(jac).all()
        gram.append((jac@jac.T).numpy())
        if cold:
            # Reconstruct the real per-pair penalty with the independent PyTorch adapter.
            h=T.tensor(pack(x[i:i+1])[0]);by=[]
            for k in range(2):
                z=T.tensor(latent[i,k:k+1]);cost=T.tensor(y[i,k:k+1])
                pred=Frozen(h,T.tensor(slope[-1,i])).eval()
                val=local_risk_penalty(actor,hist,m.detach()[None],z,T.tensor(S[None]),cost,pred)
                g=T.cat([u.flatten() for u in T.autograd.grad(val.penalty,tuple(actor.parameters()))])
                T.testing.assert_close(g,jac.T@val.location_gradient[0],atol=1.e-11,rtol=0.)
                by.append(val.location_gradient[0].numpy())
            truth.append(by)
    assert digest(export(actor))==p.STATE
    a=np.tanh(latent)
    s=(latent[:,:,0]-latent[:,:,1])/(2*S**2)
    dy=y[:,:,0]-y[:,:,1]
    pred=np.einsum('rpd,mrd->mrp',a[:,:,0]-a[:,:,1],slope)
    jac_term=(1-a*a).mean(2)[None]*slope[:,:,None]
    gs=(dy[None]-pred)[...,None]*s[None]+jac_term
    if cold:np.testing.assert_allclose(gs[-1],truth,rtol=0,atol=1e-10)
    diff=gs[:,:,0]-gs[:,:,1]
    energy=.5*np.einsum('mri,rij,mrj->mr',diff,np.array(gram),diff)
    return np.asarray(mu),pred,gs,energy,np.asarray(gram)

def stats(y,pred,gs,energy,clear):
    dy=y[:,:,0]-y[:,:,1];eligible=abs(dy)>=.01
    changed=clear[:,:,0]!=clear[:,:,1]
    errors=((dy[None]-pred)**2).mean(2)
    rows={}
    ix=np.arange(48);rng=np.random.default_rng(981)
    bs=np.hstack([rng.choice(ix[ix%4//2==j],(10000,24)) for j in (0,1)])
    def band(a):return np.percentile(a[bs].mean(1),[2.5,97.5]).tolist()
    for i,name in enumerate(ARMS):
        def per(mask,switch=False):
            signal=clear[:,:,1].astype(float)-clear[:,:,0].astype(float) if switch else dy
            return dict(n=int(mask.sum()),correct=int(((signal*pred[i]>1e-14)&mask).sum()),
                        tied=int(((np.abs(pred[i])<1e-14)&mask).sum()))
        sides={}
        for j,key in enumerate(['front','rear']):
            sel=ix%4//2==j
            sides[key]=dict(rmse=float(np.sqrt(errors[i,sel].mean())),energy=float(energy[i,sel].mean()),
                     direction=per(eligible&sel[:,None]),switch=per(changed&sel[:,None],True))
        rows[name]=dict(rmse=float(np.sqrt(errors[i].mean())),energy=float(energy[i].mean()),direction=per(eligible),
            switch=per(changed,True),sides=sides,mean_gradient=gs[i].mean((0,1)).tolist(),
            mse_change_vs_zero=band(errors[i]-errors[0]),energy_change_vs_zero=band(energy[i]-energy[0]))
    h=rows['history'];z=rows['zero']
    gate=dict(error=h['rmse']<.9*z['rmse'] and h['rmse']<rows['pooled']['rmse'] and h['rmse']<rows['current']['rmse'],
              variance=h['energy']<.9*z['energy'] and h['energy_change_vs_zero'][1]<0,
              prediction_ci=h['mse_change_vs_zero'][1]<0)
    for k in ['front','rear']:
        v=h['sides'][k];dc=v['direction']
        gate[k+'_direction']=dc['n']>=8 and dc['correct']>=.75*dc['n']
        gate[k+'_stable']=v['energy']<=z['sides'][k]['energy']
    return dict(metrics=rows,gate=gate,passed=all(gate.values()))

def analyze(x,latent,cost,clear,params,guard,cold):
    assert x.shape==(48,6,120) and latent.shape==(48,2,2,2) and cost.shape==clear.shape==(48,2,2)
    a=np.tanh(latent)
    slopes,folds=fit(pack(x),a[:,:,0]-a[:,:,1],cost[:,:,0]-cost[:,:,1],cold)
    mu,pred,gs,e,gram=gradients(x,latent,cost,slopes,params,cold,guard)
    return dict(**stats(cost,pred,gs,e,clear),slopes=slopes.tolist(),folds=folds,mu=mu.tolist(),pred=pred.tolist(),
                gradients=gs.tolist(),energy=e.tolist(),gram=gram.tolist())
