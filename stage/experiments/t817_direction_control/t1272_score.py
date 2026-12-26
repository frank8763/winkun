"""T1272. Post-seal attribution. No choice of model or interpolation weight."""
from t1178_control import *
import math,numpy as np
from collections import Counter
PRE=R/'t1271_drive_impulse'
ORDER='PDEMFHJKLVWXB'
F='F6:T1109-'
D6='D6:T1109-F0011-W0-V1'
GAIN={'pairs':['22','74','8','94'],'registered':[F+'F0011-W1-V0-B2'],'squares':[F+'F0011-W1-V0',F+'F0012-W1-V0']}
LOSS={'pairs':['0'],'registered':[F+'F0006-W1-V0-B2',D6],'squares':[]}
def sg(x):return int(x>1e-10)-int(x< -1e-10)
def bounds(items,cold):
    # Strict signed inequality against 1e-10. Never evaluate or recommend a mixture.
    impossible=[];lower=[];upper=[]
    for name,r in items:
        s=sg(r['truth']);a=s*r['Q'][12]-1e-10;b=s*r['Q'][10]-1e-10
        if a<=0 and b<=0:impossible.append(name)
        elif a>0 and b>0:continue
        else:
            if cold:q=-a/(b-a)
            else:q=abs(a)/(abs(a)+abs(b))
            assert 0<=q<=1 and abs((1-q)*a+q*b)<1e-9
            (lower if b>0 else upper).append([q,name])
    lo=max(lower) if lower else [0.,'closed']
    hi=min(upper) if upper else [1.,'closed']
    return dict(n=len(items),both_fail=sorted(impossible),strict_lower=sorted(lower),strict_upper=sorted(upper),
       lower=lo,upper=hi,feasible=not impossible and lo[0]<hi[0])
def table(g,cold):
    keys=sorted(k for k,v in g.items() if v.get('complete'))
    if cold:
        sets=[{k for k in keys if sg(g[k]['Q'][i])*sg(g[k]['truth'])>0} for i in range(len(ORDER))]
        mae=[math.fsum(abs(g[k]['Q'][i]-g[k]['truth']) for k in keys)/len(keys) for i in range(len(ORDER))]
    else:
        import torch as t
        x=t.tensor([g[k]['Q'] for k in keys],device='cuda',dtype=t.float64)
        y=t.tensor([g[k]['truth'] for k in keys],device='cuda',dtype=t.float64)[:,None]
        ok=((x>1e-10)&(y>1e-10))|((x< -1e-10)&(y< -1e-10))
        sets=[{k for k,f in zip(keys,z) if f} for z in ok.T.tolist()]
        mae=(x-y).abs().mean(0).tolist()
    for k in keys:assert [k in s for s in sets]==g[k]['right']
    def change(i,j):return dict(fixed=sorted(sets[i]-sets[j]),lost=sorted(sets[j]-sets[i]))
    compared={ORDER[i]:{ORDER[j]:change(i,j) for j in range(11) if i!=j} for i in (7,9,10,11,12)}
    links={ORDER[j]+'_'+ORDER[i]:change(i,j) for i,j in [(11,7),(10,12),(12,7),(10,11),(11,9),(10,9),(7,9)]}
    return dict(n=len(keys),total=len(g),correct=list(map(len,sets)),mae=mae,delta=compared,links=links,
      wrong={ORDER[i]:sorted(set(keys)-sets[i]) for i in (7,9,10,11,12)},
      missing=sorted(k for k,v in g.items() if not v['valid']),
      short=sorted(k for k,v in g.items() if v['valid'] and not v['complete']),
      no_loss={ORDER[i]:all(not o['lost'] for o in compared[ORDER[i]].values()) for i in [11,12]},
      mae_pass={ORDER[i]:mae[i]<=min(mae[:11]) for i in [11,12]},
      coverage=dict(Counter(g[k]['coverage'] for k in keys)))
def classify(r):
    v,k,x,b,w=[r['right'][j] for j in (9,7,11,12,10)]
    def transition(i,j):return 'fix' if j and not i else 'loss' if i and not j else 'kept' if i else 'wrong'
    return dict(state_axle=transition(k,x),state_body=transition(b,w),read_I=transition(k,b),read_W=transition(x,w),
                start=transition(v,x),external=transition(v,w),bridge=transition(v,k))
def score(out,role):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    prev=load(PRE/(role+'.json'));old=prev['data'];fc=load(out/(tag+'.json'))['data']
    assert old['estimate_order'].replace(' ','')==ORDER[:11]
    assert set(fc['arms'])==set(old['arms'])
    groups={};tables={};selected={};all_prior=[]
    for field,prior in old['groups'].items():
        result=groups[field]={}
        for key,r in prior.items():
            p=fc['groups'][field][key]
            assert p['names']==r['names'] and p['valid']==r['valid']
            z=result[key]=dict(names=p['names'],valid=p['valid'])
            if not p['valid']:continue
            q=p['Q'];u=r['Q']
            assert max(abs(q[a]-u[b]) for a,b in [(0,9),(1,7),(4,10)])<=1e-9
            z.update(complete=r['complete'],truth=r['truth'],Q=u+[q[2],q[3]],effects=p['effects'],
                     coverage=r['coverage'],lengths=r['lengths'],observed_beats=r['tracking']['beats'])
            if field!='squares':z.update({k:r[k] for k in ('s','pred_s','kind','support','real_conflict')})
            if not r['complete']:continue
            z['right']=r['right']+[sg(a)*sg(r['truth'])>0 for a in q[2:4]]
            z['events']=classify(z)
            if any(z['right'][:11]):all_prior.append((field+'/'+key,z))
            if key in GAIN[field]+LOSS[field]:
                kind='fix' if key in GAIN[field] else 'loss';assert z['events']['external']==kind
                z['focus']=kind
                z['both_state']=z['events']['state_body']==z['events']['state_axle']==kind
                z['final_motion']=({m:r['tracking'][m][-1] for m in ('W','actual')} if r['tracking']['beats'] else {})
                selected[field+'/'+key]=z
        t=tables[field]=table(result,cold);ref=prev['summary']['tables'][field]
        assert t['correct'][:11]==ref['correct'] and t['missing']==ref['missing'] and t['short']==ref['short']
        assert t['links']['V_W']==dict(fixed=sorted(GAIN[field]),lost=sorted(LOSS[field]))
    assert len(selected)==10
    tests={}
    for what in ('fix','loss'):
        rows={k:v for k,v in selected.items() if v['focus']==what}
        tests[what]=dict(n=len(rows),both=sorted(k for k,v in rows.items() if v['both_state']),
              body=sorted(k for k,v in rows.items() if v['events']['state_body']==what),
              axle=sorted(k for k,v in rows.items() if v['events']['state_axle']==what),
              every=all(v['both_state'] for v in rows.values()))
    certificates=dict(ten=bounds(sorted(selected.items()),cold),protected=bounds(sorted(all_prior),cold))
    ordered={k:v for k,v in groups['registered'].items() if v['valid'] and v['s']}
    cases={k:v for k,v in ordered.items() if v['kind'] in ('loss','gain')}
    assert sorted(cases)==old['cases'] and len(cases)==13 and len(ordered)==58
    assert all(v['s']==v['pred_s'] and not v['support'] for v in cases.values())
    risk=prev['summary']['risk'].copy()
    assert sum(bool(v['support']) for v in ordered.values())==2 and sum(bool(v['real_conflict']) for v in ordered.values())==46
    for k,pat in [('permit',[True,False]),('reject',[False,True]),('conversion',['front','rear'])]:
        assert sum(v['roles' if k=='conversion' else 'safety']==pat for v in old['arms'].values())==risk[k]
    for name in 'KVWXB':
        j=ORDER.index(name)
        risk[name+'_conflicts']=sum(v['pred_s']*sg(v['Q'][j])<0 for v in ordered.values())
        risk[name+'_13']=dict(correct=sum(v['right'][j] for v in cases.values()),
          predicted_conflicts=sum(v['pred_s']*sg(v['Q'][j])<0 for v in cases.values()))
    risk['actual_13']=sum(bool(v['real_conflict']) for v in cases.values())
    p,r,t=[tables[k] for k in ('pairs','registered','squares')]
    near=prev['summary']['near_FHJKLV']+[prev['summary']['near_W']]
    gates={}
    for name in 'XB':
        j=ORDER.index(name)
        def ok(k):return groups['pairs'][k]['right'][j]
        req=[F+f'F{n:04d}-W1-V0-B2' for n in (3,6,11,12)]+['N6:T1109-F0004-W1-V0-B1']
        gates[name]=dict(primary=p['correct'][j]>=162 and p['no_loss'][name] and p['mae_pass'][name],
          registered=r['correct'][j]>=402 and r['no_loss'][name] and r['mae_pass'][name],
          interaction=t['n']==64 and t['correct'][j]*100>=95*64 and t['no_loss'][name],
          focus=all(ok(k) for k in ('6','12','37','86','94','0','22','53','110','8','74')) and all(groups['registered'][k]['right'][j] for k in req),
          timeout=sum(ok(k) for k in ('0','18','22','102'))>=2,near=near[-1]<=min(near),
          motion='not independently requalified',candidate=False)
    return dict(groups=groups,cases=sorted(cases),order=ORDER,effects='X-K W-B B-K W-X W-B-X+K avg_state avg_readout X-V W-X K-V B-K W-B',
          observed='W and actual columns from T1271 only, common whole beats'),dict(tables=tables,tests=tests,
          certificates=certificates,risk=risk,gates=gates,near=near[-1],actor_authorized=False,candidate=False)
