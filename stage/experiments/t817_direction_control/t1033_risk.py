"""One predeclared J-only temporal decomposition. All old weights stay frozen."""
import math
import numpy as np
from t1031_risk import feature,score as old_score,confirm,decision_equal as old_equal,direction
def fit(data,gpu,cold=False):
    assert len(data)==48 and [r['i'] for r in data]==list(range(48))
    X=np.array([r['late'] for r in data],dtype=float)
    y=np.array([r['labels'] for r in data],dtype=float)
    assert X.shape==(48,25) and y.shape==(48,6) and np.isfinite(X).all() and np.isfinite(y).all()
    n=len(data);mu=X.mean(0);sd=X.std(0)
    keep=sd>=1.e-9;sd[~keep]=1.
    u=np.c_[np.ones(n),((X-mu)/sd)*keep]
    eye=np.eye(u.shape[1]);eye[0,0]=0.
    if cold:
        a=np.vstack([u,math.sqrt(.001*n)*eye]);b=np.vstack([y,np.zeros((len(eye),6))])
        gpu.check()
        if gpu.meta['enabled']:
            import torch
            w=torch.linalg.lstsq(torch.tensor(a,device='cuda',dtype=torch.float64),torch.tensor(b,device='cuda',dtype=torch.float64),driver='gels').solution.cpu().numpy()
            gpu.check()
        else:
            q,r=np.linalg.qr(a);w=np.linalg.solve(r,q.T@b)
    else:w=np.linalg.solve(u.T@u+.001*n*eye,u.T@y)
    return dict(n=n,mu=mu.tolist(),sd=sd.tolist(),keep=keep.tolist(),w=w.tolist())
def score(records,model,old,cold=False):
    ans=old_score(records,old,cold)
    for d,v in zip(records,ans,strict=True):
        x=d['late']
        if x is None:continue
        u=np.r_[1.,(np.array(x)-model['mu'])/model['sd']*model['keep']]
        if cold:
            pred=[math.fsum(xx*ww for xx,ww in zip(u,col,strict=True)) for col in np.asarray(model['w']).T]
            h=pred[:2];f=[pred[2:4],pred[4:]]
            result=[min(*h,*col) for col in f]
        else:
            seq=(u@np.array(model['w'])).reshape(3,2)
            h=seq[0].tolist();f=seq[1:].tolist()
            result=np.minimum(seq[0],seq[1:]).min(1).tolist()
        v['late'].update(history=h,future=f,temporal=result)
    return ans
def decision_equal(a,b):
    old_equal(a,b)
    for l,r in zip(a,b,strict=True):
        if l['late'] is None:continue
        for label in ('temporal','future'):
            x,y=[np.array(p['late'][label]) for p in (l,r)]
            if label=='future':x,y=(v.min(1) for v in (x,y))
            assert np.array_equal(x>=.05,y>=.05) and direction(x[1]-x[0])==direction(y[1]-y[0])
