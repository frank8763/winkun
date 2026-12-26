from t1203_register import *
from collections import Counter
import math
def check(out,view):
    names=['COLD_VIEW','MAIN_VIEW'] if view else ['INDEPENDENT','MAIN']
    a,b=[load(out/(name+'.json'))['findings'] for name in names]
    assert a.keys()==b.keys() and len(a)==(2052 if view else 3875)
    errors=[]
    for k,v in a.items():
        w=b[k]
        if view:assert v[:2]==w[:2]
        else:assert v[1:]==w[1:]
        j=2 if view else 0
        for x,y in zip(v[j],w[j],strict=True):
            assert math.isfinite(x-y) and abs(x-y)<=1e-9
            errors.append(abs(x-y))
    meta=dict(rows=len(a),max_delta=max(errors),hashes=[sha(out/(k+'.json')) for k in names])
    if view:return meta
    def count(rows):
        labels=['logit','mean','geometry','residual','logit_geometry','mean_geometry','all_four']
        def forced(i):
            keys=[k for k in rows if rows[k][1][i]]
            return dict(pairs=len(keys),distinct_negative=len({k.split('|')[1] for k in keys}),
                        same_start=sum(rows[k][3] for k in keys),example=min(keys,default=None))
        return dict(n=len(rows),by_order={t:forced(j) for j,t in enumerate(labels)},change=dict(Counter(v[2] for v in rows.values())))
    pos=sorted(set(k.split('|')[0] for k in a))
    assert len(pos)==5
    sub={p:count({k:v for k,v in a.items() if k.startswith(p+'|')}) for p in pos}
    assert all(v['n']==775 for v in sub.values())
    return dict(**meta,overall=count(a),positive=sub)
if __name__=='__main__':
    role=os.environ['STAGE_ROLE'];out=start(role)
    v=role=='CHECK'
    finish(out,role,'VIEW_SEALED' if v else 'ORDER_AUDIT_ONLY',findings=check(out,v))
