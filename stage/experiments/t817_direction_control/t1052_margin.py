"""Fixed scalar margin from a previous early-switch development reference. No new outcomes."""
from pathlib import Path
import numpy as np
def margin(pred,rows):
    assert len(pred)==len(rows)==64
    values=[];ref=[]
    for i,(p,r) in enumerate(zip(pred,rows,strict=True)):
        assert i==p['i']==r['i'] and p['late'] and r['family']==i//8
        x=p['late']
        arms={a['arm']:a for a in r['arms']}
        ref.append([x['joint'][j]-min(arms[k]['gap']) for j,k in enumerate(('unbraked','advance'))])
        assert r['arms'][2]['arm']=='advance' and r['arms'][3]['arm']=='unbraked'
        values.append([min(x['history']+([0.] if x['hit'][j]>=.5 else x['free'][j]))-min(r['arms'][3-j]['gap']) for j in (0,1)])
    a=np.maximum(0.,np.array(values).reshape(8,16).max(1)).tolist()
    b=[max([0.]+[z for y in ref[i:i+8] for z in y]) for i in range(0,64,8)]
    assert a==b
    return dict(q=max(a),layout_maxima=a,starts=64,layouts=8,source='T1034',fit=0)
def projected(v,q,cold):
    if v is None:return dict(point=None,allow=[False]*2,raw_allow=[False]*2)
    assert q>=0.
    if cold:
        point=[max(0.,min(v['history']+([0.] if v['hit'][j]>=.5 else v['free'][j]))) for j in [0,1]]
        def allow(c):
            return [v['breach']<.5 and v['hit'][j]<.5 and point[j]-c>=.05 for j in [0,1]]
    else:
        x=np.maximum(v['joint'],0.);point=x.tolist()
        def allow(c):return ((v['breach']<.5)&(np.array(v['hit'])<.5)&(x-c>=.05)).tolist()
    return dict(point=point,allow=allow(q),raw_allow=allow(0.))
