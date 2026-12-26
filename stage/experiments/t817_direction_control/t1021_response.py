"""Frozen four-column regression. True limiting roles never enter this predictor."""
import numpy as np
from t1007_features import R,read,fixed
import t1021_ref as original
import t905_panel as t
WEIGHTS=R/'t1019_alignment/WEIGHTS.json'
SHA='fb9e2fa9f2a91d78c40b1caef754d4ec47fa65d73e11d45335781151b5894c9f'
def check():
    rec=WEIGHTS.parent/'LOCAL_READBACK.json'
    assert fixed.sha(rec)=='dec91f78f3a57050708ee5591f3d535eb2cd2bff3db2c208e31d9230ae0312d0'
    t.check_receipt(rec)
    assert fixed.sha(WEIGHTS)==SHA and read(WEIGHTS.parent/'AUDIT.json')['weights']==SHA
def forecast(rows,cold,device,watch,synthetic=False):
    watch()
    if synthetic:
        w=dict(mean=[0.]*21,scale=[1.]*21,fallback=[.07,.07,.07,.07],
            coef=np.random.default_rng(31015).normal(0,.006,(253,4)).tolist())
    else:
        assert fixed.sha(WEIGHTS)==SHA
        w=read(WEIGHTS)
    mu=np.array(w['mean']);sd=np.array(w['scale']);B=np.array(w['coef'])
    x=np.array([r['feature'] if r['feature'] is not None else mu for r in rows])
    missing=[j for j,r in enumerate(rows) if r['feature'] is None]
    assert B.shape==(253,4) and x.shape==(192,21)
    if cold:
        import torch as T
        z=((T.tensor(x,device=device)-T.tensor(mu,device=device))/T.tensor(sd,device=device)).clamp(-4.,4.)
        q=T.triu_indices(21,21,device=device)
        design=T.cat([T.ones_like(z[:,:1]),z,z[:,q[0]]*z[:,q[1]]],dim=1)
        g=(design@T.tensor(B,device=device)).cpu().numpy()
        g[missing]=w['fallback']
        cost=lambda d:max(0.,min(1.,1.-min(d)/.1))
        p=np.array([cost(v[:2])-cost(v[2:]) for v in g])
    else:
        z=np.clip((x-mu)/sd,-4.,4.)
        a,b=np.triu_indices(21)
        g=np.c_[np.ones(len(z)),z,z[:,a]*z[:,b]]@B
        g[missing]=w['fallback']
        c=np.clip(1.-g.reshape(-1,2,2).min(2)/.1,0.,1.)
        p=c[:,0]-c[:,1]
    assert np.isfinite(g).all() and p.shape==(192,)
    return p,g.tolist()


