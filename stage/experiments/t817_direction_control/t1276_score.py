"""T1276. Frozen differential motor response evaluated on the original TRAIN masks."""
from t1178_control import *
import math,numpy as np
from collections import Counter
PRE=R/'t1273_clipped_impulse'
ZREF=R/'t1275_axial_travel'
ORDER='PDEMFHJKLVWXBYZAN'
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
       limit_nonzero=sum(sg(max(abs(rows[k]['end'][i]) for i in (1,4)))>0 for k in keys),
       both_wheels_pass=[k for k in keys if rows[k].get('limit_pass')])
def predicted(seq,n,cold):
    if n<1:return []
    if cold:
        rows=[]
        for r in seq[:n]:
            l,h,x,y,a,b,c=[z-t for z,t in zip(r,seq[0])]
            rows.append([l,h,.5*(l+h),x,y,math.remainder(a,2000*math.pi),b,c])
        return rows
    a=np.asarray(seq[:n]);r=a-a[0]
    r[:,4]=1000*np.arctan2(np.sin(r[:,4]/1000),np.cos(r[:,4]/1000))
    return np.column_stack((r[:,:2],r[:,:2].mean(1),r[:,2:])).tolist()
def signed(vals,cold):
    if cold:
        co=[-1,1] if len(vals)==2 else [1,-1,-1,1]
        return [[math.fsum(c*z for c,z in zip(co,col)) for col in zip(*batch)] for batch in zip(*vals)]
    n=min(map(len,vals))
    if not n:return []
    a=np.stack([v[:n] for v in vals])
    return (a[1]-a[0] if len(vals)==2 else (a[3]-a[2])-(a[1]-a[0])).tolist()
def motion(ref,pred,cold):
    n=ref['beats'];assert n==len(pred)
    result=dict(beats=n,N=pred)
    if not n:return result
    real=ref['actual'];result.update(actual=real)
    same=[5,6,7]
    assert max(abs(x[i]-y[i]) for x,y in zip(pred,ref['Y']) for i in same)<1e-9
    if n<2:return result
    x=real[-1];y=pred[-1]
    err=[abs(a-b) for a,b in zip(x,y)] if cold else abs(np.subtract(x,y)).tolist()
    for i in same:assert err[i]==ref['errors']['Y'][i]
    good=[sg(u)*sg(v)>0 and a<abs(u) for u,v,a in zip(x,y,err)]
    result.update(error=err,better=all(good[i] for i in (0,1,2,3,5)),wins=good)
    return result
def stats(items,ref,cold):
    pool=[v for v in items if v['beats']>=2]
    assert len(pool)==ref['n']
    errors=[v['error'] for v in pool]
    vals=[math.fsum(a)/len(pool) for a in zip(*errors)] if cold else np.mean(errors,axis=0).tolist()
    prev={k:ref[k] for k in ('zero','L','V','W','Y','A')}
    same=[5,6,7]
    assert all(vals[j]==prev['Y'][j] for j in same)
    passed=[v<=min(x[j] for x in prev.values()) for j,v in enumerate(vals)]
    return dict(n=len(pool),N=vals,**prev,passed=passed,pass_all=all(passed),improved=sum(q['better'] for q in pool))
def score(out,role):
    cold=role=='INDEPENDENT'
    fc=load(out/('FORECAST.json' if cold else 'MAIN_FORECAST.json'))
    old=load(ZREF/(role+'.json'));summary=old['summary'];old=old['data']
    prev=load(PRE/(role+'.json'));orig=prev['data'];ref=prev['summary']
    assert old['order']==ORDER[:-1] and set(fc['data']['arms'])==set(orig['arms'])
    arms={}
    for n,rec in sorted(fc['data']['arms'].items()):
        track=orig['arms'][n]['tracking']
        arms[n]=motion(track,predicted(rec['endpoints'],track['beats'],cold),cold)
    whole=stats(arms.values(),summary['arm_tracking'],cold)
    groups={};tables={}
    for field,prior in old['groups'].items():
        g=groups[field]={}
        for key,a in prior.items():
            b=fc['data']['groups'][field][key]
            assert a['names']==b['names'] and a['valid']==b['valid']
            v=g[key]=dict(valid=a['valid'],names=a['names'])
            if not v['valid']:continue
            n=a['observed_beats'];parts=b['parts']
            assert abs(a['Q'][-1]-b['A'])<=1e-9 and 0<=n<=len(parts)
            track=orig['groups'][field][key]['tracking']
            assert n==track['beats']
            pred=signed([arms[k]['N'] for k in a['names']],cold)
            def interval(i,j):
                if cold:return [x-y for x,y in zip(parts[j-1],parts[i-1])]
                return np.subtract(parts[j-1],parts[i-1]).tolist()
            v.update(complete=a['complete'],coverage=a['coverage'],truth=a['truth'],Q=a['Q']+[b['N']],
                 lengths=a['lengths'],observed_beats=n,end=parts[-1],window=interval(7,12),
                 prefix=parts[n-1] if n else None,tracking=motion(track,pred,cold))
            if field!='squares':
                v.update({k:a[k] for k in ('s','pred_s','kind','support','real_conflict')})
            if not a['complete']:continue
            v['right']=a['right']+[sg(a['truth'])*sg(b['N'])>0]
            if n>=2:
                votes=[];checks=[]
                for i in [0,1]:
                    real=track['actual'][-1][i];before=track['Y'][-1][i]
                    now=pred[-1][i];x=parts[n-1][3*i:3*i+3]
                    assert abs(sum(x)-before)<1e-9 and abs(before-x[1]-now)<1e-9
                    err=before-real;residual=now-real
                    ok=sg(x[1])*sg(err)>0 and abs(x[1])>abs(residual) and sg(now)*sg(real)>0 and abs(residual)<abs(err)
                    votes.append(ok);checks.append([real,before,x[1],now,err,residual])
                v.update(limit_pass=all(votes) and a['coverage']=='full',wheel_tests=votes,wheel_detail=checks)
        u=tables[field]=table(g,cold);p=summary['tables'][field]
        assert u['correct'][:-1]==p['correct'] and u['missing']==p['missing'] and u['short']==p['short']
        assert max(abs(i-j) for i,j in zip(u['mae'][:-1],p['mae']))<=1e-9
        assert u['changes_WY']==p['changes_WY']
        u['tracking']=stats((g[k]['tracking'] for k in sorted(g) if g[k].get('complete') and g[k]['coverage']=='full'),summary['tables'][field]['tracking'],cold)
    ordered={k:v for k,v in groups['registered'].items() if v['valid'] and v['s']}
    cases={k:v for k,v in ordered.items() if v['kind'] in ('loss','gain')}
    assert sorted(cases)==old['cases'] and len(cases)==13 and len(ordered)==58
    risk=summary['risk'].copy()
    risk.update(N_conflicts=sum(sg(v['Q'][-1])*v['pred_s']<0 for v in ordered.values()))
    assert sum(bool(v['support']) for v in ordered.values())==risk['support']==2
    assert sum(bool(v['real_conflict']) for v in ordered.values())==risk['real_conflicts']==46
    assert all(v['s']==v['pred_s'] and not v['support'] for v in cases.values())
    for k,pat in [('permit',[True,False]),('reject',[False,True]),('conversion',['front','rear'])]:
        assert sum(v['roles' if k=='conversion' else 'safety']==pat for v in orig['arms'].values())==risk[k]
    p,r,t=[tables[k] for k in ('pairs','registered','squares')]
    def ok(k,field='pairs'):return groups[field][k]['right'][-1]
    d6='D6:T1109-F0011-W0-V1'
    focus=['F6:T1109-'+a+'-W1-V0-B2' for a in ('F0003','F0006','F0011','F0012')]+['N6:T1109-F0004-W1-V0-B1',d6]
    tests=dict(primary=p['n']==170 and p['correct'][-1]>=162 and p['protected'],
       registered=r['n']==404 and r['correct'][-1]>=402 and r['protected'],
       interaction=t['n']==64 and t['correct'][-1]*100>=95*64 and all(not o['lost'] for o in t['delta'].values()),
       focus=all(ok(k) for k in ('6','12','37','86','94','0','22','53','110','8','74','118')) and all(ok(k,'registered') for k in focus) and all(ok(k,'squares') for k in ['F6:T1109-F0011-W1-V0','F6:T1109-F0012-W1-V0']),
       timeout=sum(ok(k) for k in ('0','18','22','102'))>=2,near=summary['tests']['near'],tracking=whole['pass_all'] and all(v['tracking']['pass_all'] for v in tables.values()) and all(groups['pairs'][k]['tracking']['better'] for k in ('0','22','74')),
       keep=all(ok(k) for k in ('0','8','118')) and ok(d6,'registered'),
       repair=ok('22') and ok('110') and ok('F6:T1109-F0012-W1-V0','squares'),support=all(bool(v['support']) for v in cases.values()))
    mechanism=all(v['limit_pass'] for v in [groups['pairs']['22'],groups['pairs']['110'],groups['squares']['F6:T1109-F0012-W1-V0']])
    sat=np.stack([x['sat'] for x in fc['data']['arms'].values()])
    assert sum(x['length']-100 for x in fc['data']['arms'].values())==677400
    return dict(arms=arms,groups=groups,order=ORDER,cases=sorted(cases),columns=fc['columns'],
        wheel_columns='actual Y_minus_I limit N_minus_I error_before error_after, relative to I since step 100 in mm',
        track_columns=orig['tracking_columns']),dict(tables=tables,tests=tests,limit_hypothesis=mechanism,
        sat_IWY=sat.sum(0).tolist(),max_closure=max(x['closure'] for x in fc['data']['arms'].values()),
        risk=risk,near=summary['near'],arm_tracking=whole,candidate=all(tests.values()),actor_authorized=False)
