"""One predeclared fixed-weight comparison. Never invoked by the simulator."""
import numpy as np
from t1035_risk import score as original,decision_equal,feature,confirm
def score(records,model,cold):
    ans=original(records,model,cold)
    for x in ans:
        v=x['late']
        if v is None:continue
        # Contact flags still determine refusal, but do not replace continuous forecasts.
        v['separate']=[min(*v['history'],*y) for y in v['free']]
        v['reject']=[v['breach']>=.5 or p>=.5 for p in v['hit']]
    return ans
def verify(left,right):
    decision_equal(left,right)
    for x,y in zip(left,right,strict=True):
        if x['late'] is None:continue
        for z in (x,y):
            v=z['late'];raw=np.asarray(v['separate']);release=(raw>=.05)&~np.array(v['reject'])
            assert np.array_equal(release,(np.asarray(v['joint'])>=.05)&(v['breach']<.5))
        def sign(t):return int(t>1e-9)-int(t< -1e-9)
        assert sign(np.diff(x['late']['separate'])[0])==sign(np.diff(y['late']['separate'])[0])
