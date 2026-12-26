"""T1019 matched geometry ensemble. Independent batched NumPy and per-member torch forward passes."""
import numpy as np
from t1007_features import R,read
WEIGHTS=R/'t1019_alignment/MATCHED.json'
SHA='9c99dc6d745d6507cdb42a618b69a7d9adf7928371524f17a2d6d2ccccaf4105'
def predict(rows,cold,device,watch,synthetic=False):
    if synthetic:
        rng=np.random.default_rng(146)
        w=dict(mean=[0.]*21,scale=[1.]*21,ym=.002,ys=.1,params=[rng.normal(0,.12,(8,i,j)) for i,j in
             ((21,64),(1,64),(64,64),(1,64),(64,1),(1,1))])
    else:w=read(WEIGHTS)
    mu=np.array(w['mean']);sd=np.array(w['scale'])
    missing=[i for i,r in enumerate(rows) if r['feature'] is None]
    x=np.array([r['feature'] if r['feature'] is not None else mu for r in rows])
    params=list(map(np.asarray,w['params']))
    assert sum(p.size for p in params)==8*(22*64+65*64+65)
    if cold:
        import torch as T
        z=((T.tensor(x,device=device)-T.tensor(mu,device=device))/T.tensor(sd,device=device)).clamp(-4.,4.)
        acc=[]
        for i in range(8):
            watch()
            h=z
            for j in (0,2,4):
                h=T.nn.functional.linear(h,T.tensor(params[j][i].T.copy(),device=device),T.tensor(params[j+1][i,0],device=device))
                if j<4:h=T.relu(h)
            acc.append(h)
        pred=(T.stack(acc).mean(0)*w['ys']+w['ym']).cpu().numpy().ravel()
    else:
        z=((x-mu)/sd).clip(-4,4);a,b,c,d,e,f=params
        h=np.maximum(0,z@a+b)
        h=np.maximum(0,h@c+d)
        pred=(h@e+f).mean(0).ravel()*w['ys']+w['ym']
    pred[missing]=w['ym']
    assert pred.shape==(192,) and np.isfinite(pred).all()
    return pred.clip(-1.,1.)

