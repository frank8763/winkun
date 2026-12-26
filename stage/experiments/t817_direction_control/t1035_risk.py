"""Threshold outcomes and censoring-aware forecast. No simulator access."""
import math
import numpy as np
from t1031_risk import feature,confirm,direction,design
def ridge(x,y,gpu,cold):
    n=len(x);assert n>=8 and np.isfinite(x).all() and np.isfinite(y).all()
    mu=x.mean(0);sd=x.std(0);keep=sd>=1.e-9;sd[~keep]=1.
    u=np.c_[np.ones(n),((x-mu)/sd)*keep]
    eye=np.eye(u.shape[1]);eye[0,0]=0.
    if cold:
        A=np.vstack([u,math.sqrt(.001*n)*eye]);B=np.vstack([y,np.zeros((len(eye),y.shape[1]))])
        gpu.check()
        if gpu.meta['enabled']:
            import torch
            w=torch.linalg.lstsq(torch.tensor(A,device='cuda',dtype=torch.float64),torch.tensor(B,device='cuda',dtype=torch.float64),driver='gels').solution.cpu().numpy()
            gpu.check()
        else:
            q,r=np.linalg.qr(A);w=np.linalg.solve(r,q.T@B)
    else:w=np.linalg.solve(u.T@u+.001*n*eye,u.T@y)
    return dict(n=n,mu=mu.tolist(),sd=sd.tolist(),keep=keep.tolist(),w=w.tolist())
def fit(data,gpu,cold=False):
    assert len(data)==128 and [r['i'] for r in data]==list(range(128))
    model=dict(n=128)
    for task in ['early','late']:
        x=np.array([r[task] for r in data],float)
        assert x.shape==(128,19 if task=='early' else 25)
        y=np.array([r['labels'][task] for r in data])
        targets=np.c_[y.reshape(128,4),y.min(2)]
        q=model[task]=dict(constant=targets[:,4:].mean(0).tolist())
        if task=='early':
            c=np.array([r['cross'] for r in data],float)
            targets=np.c_[targets,c]
        else:
            h=np.array([r['h'] for r in data])
            f=np.array([r['f'] for r in data]);hit=np.array([r['hit'] for r in data],bool)
            assert np.array_equal(np.minimum(h[:,None],f),y)
            targets=np.c_[targets,h,f.reshape(128,4),h.min(1)<.05,hit]
            for j in [0,1]:
                mask=~hit[:,j];q['free'+str(j)]=ridge(x[mask],f[mask,j],gpu,cold)
        q['full']=ridge(x,targets,gpu,cold)
        q['blind']=ridge(design(x,'blind'),targets[:,:4],gpu,cold)
    return model
def score(examples,model,cold=False):
    ans=[]
    for v in examples:
        rec=dict(i=v['i'])
        for task in ['early','late']:
            if v[task] is None:rec[task]=None;continue
            obj=model[task]
            def one(key):
                q=obj[key];x=design(np.array([v[task]]),key)[0]
                u=np.r_[1.,(x-q['mu'])/q['sd']*q['keep']];w=np.array(q['w'])
                return [math.fsum(a*b for a,b in zip(u,col,strict=True)) for col in w.T] if cold else (u@w).tolist()
            y=one('full');z=one('blind')
            r=rec[task]=dict(constant=obj['constant'],split=[min(y[:2]),min(y[2:4])],direct=y[4:6],blind=[min(z[:2]),min(z[2:4])])
            if task=='early':r.update(cross=y[6:8])
            else:
                h=y[6:8];f=[y[8:10],y[10:12]];hit=y[13:15];free=[one('free0'),one('free1')]
                new=[min(*h,0. if hit[j]>=.5 else min(free[j])) for j in range(2)]
                r.update(history=h,future=f,temporal=[min(*h,*a) for a in f],breach=y[12],hit=hit,free=free,joint=new)
        ans.append(rec)
    return ans
def decision_equal(left,right):
    confirm(left,right)
    for u,v in zip(left,right,strict=True):
        for task in ('early','late'):
            r=u[task];s=v[task]
            if r is None:continue
            for k in ['constant','split','direct','blind']+(['temporal','joint'] if task=='late' else []):
                assert [x>=.05 for x in r[k]]==[x>=.05 for x in s[k]]
                assert direction(r[k][1]-r[k][0])==direction(s[k][1]-s[k][0])
            def flags(z):return z['cross'] if task=='early' else [z['breach'],*z['hit']]
            assert [x>=.5 for x in flags(r)]==[x>=.5 for x in flags(s)]
