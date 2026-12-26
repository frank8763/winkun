"""Read sealed or synthetic predictions and compare two frozen-model calculations."""
from pathlib import Path
import json
import math

import numpy as np
import t999_head as sealed

MODES = sealed.MODELS
TERMS = sealed.TERMS


def load_prediction(path: Path):
    data = json.loads(path.read_bytes())
    arms, models = data["arms"], data["models"]
    if len(arms) != len(set(arms)) or len(models) != len(set(models)):
        raise ValueError("duplicated model")
    if not set(MODES) <= set(models) <= set(arms):
        raise ValueError("missing model")
    forecast = np.asarray(data["prediction"], dtype=np.float64)
    endpoints = np.asarray(data["endpoints"], dtype=np.float64)
    if forecast.shape != (len(arms), 192) or endpoints.shape != (len(models), 192, 2):
        raise ValueError("invalid prediction shape")
    if not np.isfinite(forecast).all() or not np.isfinite(endpoints).all():
        raise ValueError("nonfinite prediction")
    for a in MODES:
        y = endpoints[models.index(a)]
        np.testing.assert_allclose(y[:,0]-y[:,1], forecast[arms.index(a)], atol=sealed.TOL, rtol=0.)
    data.update(prediction=forecast, endpoints=endpoints)
    return data


def actual_edges(rows):
    groups = {"reverse_edges": [], "same_edges": []}
    for family in range(48):
        for ordinal, edge in enumerate(sealed.EDGES):
            a, b = [rows[4*family+i] for i in edge]
            if min(a['prefix_min'],b['prefix_min']) < .05:
                continue
            da = a['cost'][0]-a['cost'][1]
            db = b['cost'][0]-b['cost'][1]
            if min(abs(da),abs(db)) >= .01:
                groups["reverse_edges" if da*db<0 else "same_edges"].append(4*family+ordinal)
    return groups


def cases(rows, forecasts, main, center, cold):
    result = {}
    for mode in MODES:
        pieces = main['terms'][mode]
        pred = forecasts['prediction'][forecasts['arms'].index(mode)]
        truth = [x['cost'][0]-x['cost'][1] for x in rows]
        ids = forecasts['coverage']['reverse_edges']
        if cold:
            target, memory, remainder, full = [], [], [], []
            for eid in ids:
                f,k = divmod(eid,4)
                u,v = (4*f+j for j in sealed.EDGES[k])
                target.append((truth[v]-truth[u])/2)
                memory.append((pieces[v][1]-pieces[u][1])/2)
                remainder.append(math.fsum((pieces[v][j]-pieces[u][j])/2 for j in (0,2,3)))
                full.append((float(pred[v])-float(pred[u]))/2)
        else:
            edges = np.array([[4*(eid//4)+j for j in sealed.EDGES[eid%4]] for eid in ids])
            changes = np.diff(np.array(pieces)[edges],axis=1).reshape(len(ids),4)/2
            target = (np.diff(np.asarray(truth)[edges],axis=1).ravel()/2).tolist()
            memory = changes[:,1].tolist()
            remainder = changes[:,(0,2,3)].sum(axis=1).tolist()
            full = (np.diff(pred[edges],axis=1).ravel()/2).tolist()
        def sign(value):
            if abs(value)<=sealed.EPS:
                return 0
            return 1 if value>0 else -1

        removed, rescued, opposed, sign_ok = [], [], [], 0
        for eid, tr, me, rest, risk in zip(ids,target,memory,remainder,full,strict=True):
            assert abs(me+rest-risk)<=sealed.TOL
            origin, after = sign(tr)==sign(me), sign(tr)==sign(risk)
            sign_ok+=origin
            if origin and not after:
                removed.append(eid)
            if after and not origin:
                rescued.append(eid)
            if sign(me)*sign(rest)==-1:
                opposed.append(eid)
        norm_me = math.sqrt(math.fsum(x*x for x in memory))
        norm_rest = math.sqrt(math.fsum(x*x for x in remainder))
        cosine = (math.fsum(x*y for x,y in zip(memory,remainder,strict=True))/(norm_me*norm_rest)
                  if norm_me and norm_rest else None)

        low = []
        for i in forecasts['safety'][mode]['flip_low']['ids']:
            r = rows[i]
            assert r['safe']==[True,False]
            contribution = list(pieces[i])
            assert abs(math.fsum(contribution)-pred[i])<=sealed.TOL
            low.append(dict(i=i,key=r['key'],center_safe=center[i],truth=truth[i],prediction=float(pred[i]),
                terms=contribution,rest=math.fsum(contribution[j] for j in (0,2,3)),
                memory_correct=sign(contribution[1])<0, prediction_correct=sign(pred[i])<0))
        assert sign_ok==main['summary'][mode]['terms']['memory']['reverse_order']
        assert sum(x['memory_correct'] for x in low)==main['summary'][mode]['only_low_interaction']
        result[mode] = dict(removed=removed,rescued=rescued,opposed=opposed,low=low,
                memory_rms=norm_me/math.sqrt(len(ids)),rest_rms=norm_rest/math.sqrt(len(ids)),cosine=cosine)
    return result


def compute(path, rows, center, cold, guard):
    p = load_prediction(path)
    assert len(rows)==len(center)==192
    assert [r['key'] for r in rows]==[f'L{i:02d}' for i in range(192)]
    for key, ids in actual_edges(rows).items():
        assert ids==p['coverage'][key],key
    low = [i for i,r in enumerate(rows) if r['safe']==[True,False]]
    assert all(low==p['safety'][m]['flip_low']['ids'] for m in MODES)
    result = sealed.compute(rows,p,cold,guard,'cpu')
    result['cases'] = cases(rows,p,result,center,cold)
    return result


def compare(a,b):
    aa,bb = (dict((k,v) for k,v in z.items() if k!='cases') for z in (a,b))
    maximum = sealed.compare(aa,bb)

    def check(x,y):
        if isinstance(x,float):
            diff=abs(x-y)
            assert diff<=sealed.TOL
            return diff
        if isinstance(x,dict):
            assert x.keys()==y.keys()
            return max((check(v,y[k]) for k,v in x.items()),default=0.)
        if isinstance(x,list):
            assert len(x)==len(y)
            return max((check(u,v) for u,v in zip(x,y,strict=True)),default=0.)
        assert x==y
        return 0.
    # Compare the integer decisions and each contribution's sign separately.
    for mode in MODES:
        for name in ('terms','outputs'):
            for x,y in zip(a[name][mode],b[name][mode],strict=True):
                assert all(np.sign(u if abs(u)>sealed.EPS else 0)==np.sign(v if abs(v)>sealed.EPS else 0)
                           for u,v in zip(x,y,strict=True))
    return max(maximum,check(a['cases'],b['cases']))
