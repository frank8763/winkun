"""T1274. Sealed contrast attribution evaluated on the original TRAIN masks."""
from t1178_control import *
import math,numpy as np
from collections import Counter
PRE=R/'t1273_clipped_impulse'
ORDER='PDEMFHJKLVWXBYZ'
def sg(a):return int(a>1e-10)-int(a< -1e-10)
def table(rows,cold):
    keys=sorted(k for k,v in rows.items() if v.get('complete'))
    if cold:
        sets=[{k for k in keys if sg(rows[k]['Q'][i])*sg(rows[k]['truth'])>0} for i in range(len(ORDER))]
        mae=[math.fsum(abs(rows[k]['Q'][i]-rows[k]['truth']) for k in keys)/len(keys) for i in range(len(ORDER))]
    else:
        import torch as t
        x=t.tensor([rows[k]['Q'] for k in keys],device='cuda',dtype=t.float64)
        y=t.tensor([rows[k]['truth'] for k in keys],device='cuda',dtype=t.float64)[:,None]
        ok=((x>1e-10)&(y>1e-10))|((x< -1e-10)&(y< -1e-10))
        sets=[{k for k,f in zip(keys,z) if f} for z in ok.T.tolist()]
        mae=(x-y).abs().mean(0).tolist()
    for k in keys:assert [k in s for s in sets]==rows[k]['right']
    delta={letter:dict(fixed=sorted(sets[-1]-s),lost=sorted(s-sets[-1])) for letter,s in zip(ORDER[:-1],sets[:-1],strict=True)}
    flips=sorted(sets[10]^sets[13])
    return dict(n=len(keys),total=len(rows),correct=list(map(len,sets)),mae=mae,delta=delta,
       wrong=sorted(set(keys)-sets[-1]),missing=sorted(k for k,v in rows.items() if not v['valid']),
       short=sorted(k for k,v in rows.items() if v['valid'] and not v['complete']),
       protected=not any(z['lost'] for z in delta.values()) and mae[-1]<=min(mae[:-1]),
       coverage=dict(Counter(rows[k]['coverage'] for k in keys)),changes_WY=flips,
       flips_rx=[k for k in flips if rows[k]['rx_dominant']],
       flips_c=[k for k in flips if rows[k]['c_decisive']],
       unequal_weight=sum(sg(rows[k]['total'][17])>0 for k in keys),
       nonzero_C=sum(sg(rows[k]['total'][2])!=0 for k in keys),
       paths_disagree=sum(sg(rows[k]['total'][11]-rows[k]['total'][13])!=0 for k in keys),
       max_abs_C=max(abs(rows[k]['total'][2]) for k in keys))
def score(out,role):
    cold=role=='INDEPENDENT'
    fc=load(out/('FORECAST.json' if cold else 'MAIN_FORECAST.json'))
    prev=load(PRE/(role+'.json'));old=prev['data'];summary=prev['summary']
    assert old['estimate_order'].replace(' ','')==ORDER[:-1]
    assert set(fc['data']['arms'])==set(old['arms'])
    groups={};tables={}
    for field,prior in old['groups'].items():
        g=groups[field]={}
        for key,a in prior.items():
            b=fc['data']['groups'][field][key]
            assert a['names']==b['names'] and a['valid']==b['valid']
            v=g[key]=dict(valid=a['valid'],names=a['names'])
            if not v['valid']:continue
            t=b['total'];beats=b['beats'];n=a['tracking']['beats']
            assert abs(a['Q'][10]-b['W'])<=1e-9 and abs(a['Q'][13]-b['Y'])<=1e-9
            assert 0<=n<=len(beats) and len(beats)==len(a['progress_delta'])
            assert max(abs(x[0]-y[0]) for x,y in zip(beats,a['progress_delta']))<1e-9
            def sumseg(i,j=None):
                if cold:return [math.fsum(q[l] for q in beats[i:j]) for l in range(len(t))]
                return np.asarray(beats)[i:j].sum(0).tolist()
            v.update(complete=a['complete'],coverage=a['coverage'],truth=a['truth'],Q=a['Q']+[b['Z']],
                 lengths=a['lengths'],observed_beats=n,total=t,early=sumseg(1,4),late=sumseg(4),
                 prefix=sumseg(0,n),tail=sumseg(n))
            for part in ['early','late','prefix']:assert abs(v[part][0]-a[part][0])<1e-9
            if field!='squares':
                v.update({k:a[k] for k in ('s','pred_s','kind','support','real_conflict')})
            if not a['complete']:continue
            s=sg(a['truth']);right=a['right']+[s*sg(b['Z'])>0]
            v['right']=right
            v['rx_dominant']=sg(t[0])*sg(t[5])>0 and abs(t[5])>sum(abs(z) for z in t[6:11])
            v['c_decisive']=(sg(t[0])*sg(t[2])>0 and abs(t[2])>abs(t[1]) and right[10]
                         and not right[13] and right[14] and s*sg(b['W']+t[2])<0)
        u=tables[field]=table(g,cold);p=summary['tables'][field]
        assert u['correct'][:-1]==p['correct'] and u['missing']==p['missing'] and u['short']==p['short']
        assert max(abs(i-j) for i,j in zip(u['mae'][:-1],p['mae']))<=1e-9
        assert u['changes_WY']==sorted(p['delta']['W']['fixed']+p['delta']['W']['lost'])
    ordered={k:v for k,v in groups['registered'].items() if v['valid'] and v['s']}
    cases={k:v for k,v in ordered.items() if v['kind'] in ('loss','gain')}
    assert sorted(cases)==old['cases'] and len(cases)==13 and len(ordered)==58
    risk=summary['risk'].copy()
    risk.update(Z_conflicts=sum(sg(v['Q'][-1])*v['pred_s']<0 for v in ordered.values()))
    assert sum(bool(v['support']) for v in ordered.values())==risk['support']==2
    assert sum(bool(v['real_conflict']) for v in ordered.values())==risk['real_conflicts']==46
    assert all(v['s']==v['pred_s'] and not v['support'] for v in cases.values())
    for k,pat in [('permit',[True,False]),('reject',[False,True]),('conversion',['front','rear'])]:
        assert sum(v['roles' if k=='conversion' else 'safety']==pat for v in old['arms'].values())==risk[k]
    p,r,t=[tables[k] for k in ('pairs','registered','squares')]
    def ok(k,field='pairs'):return groups[field][k]['right'][-1]
    d6='D6:T1109-F0011-W0-V1'
    focus=['F6:T1109-'+a+'-W1-V0-B2' for a in ('F0003','F0006','F0011','F0012')]+['N6:T1109-F0004-W1-V0-B1',d6]
    tests=dict(primary=p['n']==170 and p['correct'][-1]>=162 and p['protected'],
       registered=r['n']==404 and r['correct'][-1]>=402 and r['protected'],
       interaction=t['n']==64 and t['correct'][-1]*100>=95*64 and all(not o['lost'] for o in t['delta'].values()),
       focus=all(ok(k) for k in ('6','12','37','86','94','0','22','53','110','8','74','118')) and all(ok(k,'registered') for k in focus) and all(ok(k,'squares') for k in ['F6:T1109-F0011-W1-V0','F6:T1109-F0012-W1-V0']),
       timeout=sum(ok(k) for k in ('0','18','22','102'))>=2,near=summary['tests']['near'],tracking=summary['tests']['tracking'],
       c8=groups['pairs']['8']['c_decisive'],keep=all(ok(k) for k in ('0','118')) and ok(d6,'registered'),
       repair=ok('22') and ok('110'),support=all(bool(v['support']) for v in cases.values()))
    return dict(groups=groups,order=ORDER,cases=sorted(cases),columns=fc['beat_columns']),dict(tables=tables,
         tests=tests,hypothesis=all(tests.values()),risk=risk,near=summary['near_Y'],inherited_tracking=summary['arm_tracking'],
         zero_steps=sum(x['zero_steps'] for x in fc['data']['arms'].values()),candidate=False,actor_authorized=False)
