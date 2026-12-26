"""Frozen four-column regression. True limiting roles never enter this predictor."""
import numpy as np
from t1007_features import R,read,fixed
import t1012_stats as original
import t905_panel as t
WEIGHTS=R/'t1013_joint/WEIGHTS.json'
SHA='86ef75c8dd7bedc5a6b08fd9f74c5c03d3e727bdf4b14f0c54fd3282f6aa0b1e'
def check():
    rec=WEIGHTS.parent/'LOCAL_READBACK.json'
    assert fixed.sha(rec)=='9b3503c83bb5539c9691935eb535c3186c6a936ae8f0a886f40a42205aba3dca'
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

