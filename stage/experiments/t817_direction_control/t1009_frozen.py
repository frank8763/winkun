"""T1007 at fixed coefficients. No fitting, test-dependent scaling or tuning."""
import math
import numpy as np
import t1007_features as feat
import t1007_model as model
from t1007_features import R,N,read,DIMS
PREV=R/'t1007_split'
TRAIN=feat.SETS[:3]
WEIGHTS=PREV/'estimate/RESULT.json'
SHA='1bc360b4df6a1c9f0145bb43a7879a8bce320a54db0e6f66e702d47f0a1c21ad'

def fallback(mode,cold):
    role='cold' if cold else 'raw'
    rows=[r for k in range(16) for r in read(PREV/role/f'slot{k}/RESULT.json')['rows']
          if r['dataset'] in [p.name for p in TRAIN]]
    assert len(rows)==576 and len({(q['dataset'],q['index']) for q in rows})==576
    y=model.labels(rows,mode,cold)
    return np.array([math.fsum(x)/len(x) for x in y.T]) if cold else y.mean(0)

def predict(rows,params,cold,device,guard,synthetic=False):
    by={};raw={};meta={}
    missing=[i for i,r in enumerate(rows) if r['feature'] is None]
    assert len(rows)==N
    for mode in model.FITTED:
        guard()
        w=params[mode];mu=np.array(w['mean']);sd=np.array(w['scale']);beta=np.array(w['coef'])
        assert mu.shape==sd.shape==(21,) and min(sd)>=1.e-6 and beta.shape==(253,4)
        x=np.array([r['feature'] if r['feature'] is not None else mu for r in rows],dtype=float)
        if cold:
            import torch
            torch.set_num_threads(1)
            design=[];clipped=[]
            for i,row in enumerate(x):
                z=[(val-m)/s for val,m,s in zip(row,mu,sd,strict=True)]
                if any(abs(v)>4 for v in z):clipped.append(i)
                for j,v in enumerate(z):
                    if mode=='speed_only' and j not in (3,8) or mode=='no_motion' and j in (3,4,8,9):
                        z[j]=0.
                    else:z[j]=min(4.,max(-4.,v))
                design.append([1.,*z,*[v*r for j,v in enumerate(z) for r in z[j:]]])
            mat=torch.as_tensor(np.array(design),device=device)
            est=(mat@torch.as_tensor(beta,device=device)).cpu().numpy()
        else:
            z=(x-mu)/sd;clipped=np.flatnonzero((abs(z)>4).any(1)).tolist()
            z=np.clip(z,-4.,4.)
            if mode=='no_motion':z[:,[3,4,8,9]]=0.
            if mode=='speed_only':z[:,[j for j in range(DIMS) if j not in (3,8)]]=0.
            a,b=np.triu_indices(DIMS)
            est=np.c_[np.ones(N),z,z[:,a]*z[:,b]]@beta
        if missing:est[missing]=np.zeros(4) if synthetic else fallback(mode,cold)
        assert est.shape==(N,4) and np.isfinite(est).all()
        raw[mode]=est.tolist();by[mode]=model.decode(est,mode,cold)
        meta[mode]=dict(clipped=clipped,missing=missing)
    by['T998']=np.zeros(N) if synthetic else model.frozen(rows,cold,device,guard)
    return by,raw,meta
