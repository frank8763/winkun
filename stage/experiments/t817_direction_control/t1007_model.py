"""Equal four-output budgets for direct, distance-sorted and person-specific labels."""
import math
import numpy as np
from t1007_features import DIMS,N,R,read
from t996_trace import unpack
from t999_head import vector,scalar
MODEL=R/'t998_rate/estimate/RESULT.json'
FITTED=('direct','sorted','split','no_motion','speed_only')
EPS=1e-12


def design(features,mode,cold):
    missing=[i for i,v in enumerate(features) if v is None]
    x=np.array([v if v is not None else [0.]*DIMS for v in features],dtype=np.float64)
    train=np.array([v for v in features[:3*N] if v is not None],dtype=np.float64)
    assert train.shape[0]>0 and train.shape[1]==DIMS and np.isfinite(x).all()
    if cold:
        mean=np.array([math.fsum(c)/len(c) for c in train.T])
        scale=np.array([math.sqrt(math.fsum(d*d for d in c)/len(c)) for c in (train-mean).T])
    else:
        mean=train.mean(0);scale=train.std(0)
    scale=np.maximum(scale,1e-6)
    raw=(x-mean)/scale
    raw[missing]=0.
    z=np.clip(raw,-4,4)
    if mode=='no_motion':z[:,[3,4,8,9]]=0.
    if mode=='speed_only':z[:,[j for j in range(DIMS) if j not in (3,8)]]=0.
    if cold:
        matrix=np.column_stack([*z.T,*[z[:,i]*z[:,j] for i in range(DIMS) for j in range(i,DIMS)]])
    else:
        i,j=np.triu_indices(DIMS)
        matrix=np.concatenate([z,z[:,i]*z[:,j]],axis=1)
    assert matrix.shape==(4*N,252)
    return matrix,dict(mean=mean.tolist(),scale=scale.tolist(),missing=missing,
        clipped=np.flatnonzero(np.any(abs(raw)>4.,axis=1)).tolist())


def solve(x,y,cold,device):
    n=len(y);train=x[:n];p=train.shape[1]
    lam=.001*n
    if cold:
        import torch as T
        z=T.as_tensor(np.column_stack([np.ones(n),train]),device=device)
        reg=math.sqrt(lam)*T.eye(p+1,dtype=z.dtype,device=device)[1:]
        aug=T.cat((z,reg))
        target=T.as_tensor(np.vstack([y,np.zeros((p,4))]),device=device)
        # QR, no normal equations and an explicit unpenalized constant.
        b=T.linalg.lstsq(aug,target,driver='gels').solution
        beta=b.cpu().numpy()
        forecast=(T.as_tensor(np.column_stack([np.ones(len(x)-n),x[n:]]),device=device)@b).cpu().numpy()
    else:
        m=train.mean(0);a=train-m
        co=np.linalg.solve(a.T@a+lam*np.eye(p),a.T@(y-y.mean(0)))
        beta=np.vstack([y.mean(0)-m@co,co])
        forecast=x[n:]@co+beta[0]
    assert beta.shape==(253,4) and np.isfinite(forecast).all()
    return beta,forecast


def labels(train,mode,cold):
    if cold:
        y=[]
        for row in train:
            a,b=row['gaps'];u,v=row['cost']
            if mode=='direct':line=[.5*(u+v),u-v,*[min(1.,max(0.,1.-max(g)/.1)) for g in (a,b)]]
            elif mode=='sorted':line=sorted(a)+sorted(b)
            else:line=a+b
            y.append(line)
        return np.array(y)
    y=np.array([r['gaps'] for r in train])
    if mode=='direct':
        c=np.array([r['cost'] for r in train])
        return np.c_[c.mean(1),c[:,0]-c[:,1],np.clip(1-y.max(2)/.1,0,1)]
    if mode=='sorted':y=np.sort(y,axis=2)
    return y.reshape(-1,4)


def decode(y,mode,cold):
    if cold:
        out=[]
        for a,b,c,d in y:
            if mode=='direct':v=max(-1.,min(1.,b))
            else:
                lo,hi=(a,c) if mode=='sorted' else (min(a,b),min(c,d))
                v=max(0.,min(1.,1-lo/.1))-max(0.,min(1.,1-hi/.1))
            out.append(v)
        return np.array(out)
    if mode=='direct':return y[:,1].clip(-1.,1.)
    g=y.reshape(-1,2,2)
    nearest=g[:,:,0] if mode=='sorted' else g.min(2)
    cost=(1-nearest/.1).clip(0.,1.)
    return cost[:,0]-cost[:,1]


def frozen(test,cold,device,guard):
    model=read(MODEL);orig=np.empty(N)
    for f in range(6):
        guard()
        indices=np.flatnonzero(np.arange(N)//4%6==f)
        assert model['folds'][f]['test']==indices.tolist()
        p=unpack(model['final'][f*len(model['models'])+model['models'].index('history')])
        packets=np.array([test[j]['pack'] for j in indices])
        cmd=np.array([test[j]['commands'] for j in indices])
        pred=scalar(p,packets,cmd,'history',device)[0] if cold else vector(p,packets,cmd,'history')[0]
        orig[indices]=pred[:,0]-pred[:,1]
    return orig


def forecast(rows,cold,device,guard,synthetic=False):
    train,test=rows[:3*N],rows[3*N:]
    assert len(train)==3*N and len(test)==N
    if cold:
        import torch
        torch.set_num_threads(1)
    by={};raw={};weights={}
    for mode in FITTED:
        guard()
        x,meta=design([r['feature'] for r in rows],mode,cold)
        y=labels(train,mode,cold)
        beta,est=solve(x,y,cold,device)
        for missing in meta['missing']:
            if missing>=len(train):est[missing-len(train)]=y.mean(0)
        by[mode]=decode(est,mode,cold)
        raw[mode]=est.tolist()
        weights[mode]=dict(**meta,coef=beta.tolist())
    if not synthetic:by['T998']=frozen(test,cold,device,guard)
    assert all(v.shape==(N,) and np.isfinite(v).all() for v in by.values())
    return by,raw,weights
