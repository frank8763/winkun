"""Score after both routes are sealed. T1261 segments and T1262 reference only."""
from t1263_joint import PRE,sign,math,np,load,R
A=R/'t1261_order_compatibility'
def quality(rows,cold):
    keys=sorted(k for k,v in rows.items() if v.get('complete') and v['valid'])
    if cold:
        right={k:[sign(y)*sign(rows[k]['truth'])>0 for y in rows[k]['G']] for k in keys}
        errors=[math.fsum(abs(rows[k]['truth']-rows[k]['G'][j]) for k in keys)/len(keys) for j in range(4)]
    else:
        import torch as t
        y=t.tensor([rows[k]['G'] for k in keys],device='cuda',dtype=t.float64)
        z=t.tensor([rows[k]['truth'] for k in keys],device='cuda',dtype=t.float64)[:,None]
        ok=((z>1e-10)&(y>1e-10))|((z< -1e-10)&(y< -1e-10))
        right=dict(zip(keys,ok.tolist()));errors=(z-y).abs().mean(0).tolist()
    for k,t in right.items():
        assert rows[k]['old']==t[:3]
        rows[k]['right']=t
    good=[{k for k in keys if right[k][i]} for i in range(4)]
    delta={j:dict(fixed=sorted(good[3]-g),lost=sorted(g-good[3])) for j,g in zip('PDE',good)}
    test=all(not v['lost'] for v in delta.values()) and errors[3]<=min(errors[:3])
    def find(field):return [k for k in keys if rows[k].get(field)]
    return dict(total=len(rows),n=len(keys),correct=list(map(len,good)),delta=delta,mae=errors,
      wrong=sorted(set(keys)-good[3]),missing=sorted(k for k,v in rows.items() if not v['valid']),
      short=sorted(k for k,v in rows.items() if v['valid'] and not v['complete']),protected=test,
      wrong_everywhere=find('unreachable'),both_length_wrong=find('both_length_wrong'),
      new_length_error=find('new_length_error'),minority_flip=find('minority_flip'))
def score(out,role):
    cold=role=='INDEPENDENT'
    f=load(out/('FORECAST.json' if cold else 'MAIN_FORECAST.json'))
    a=load(A/(role+'.json'))['data']
    old=load(PRE/(role+'.json'));base=old['data'];tables={};groups={}
    for key,field in [('pairs','orders'),('registered','registered'),('squares','squares')]:
        table=groups[key]={}
        for k,r in f['groups'][field].items():
            o=base['groups'][key][k];v=a[key][k]
            assert o['names']==v['names']==r['names'] and o['valid']==r['valid']==v['valid']
            t=table[k]=r.copy()
            if not r['valid']:continue
            t.update(truth=o['truth'],G=o['G']+[r['M']],old=o['right'],complete=key=='squares' or v['complete'])
            if key=='squares':continue
            z=sign(o['truth']);dt=v['length'][1]-v['length'][0]
            agree=[sign(x)==sign(dt) for x in r['dt_end']]
            prob=r['order'][1+z] if z else 0.
            assert abs(o['truth']-v['G'])<=1e-9 and abs(r['g_end'][0]-o['G'][1])<=1e-9
            assert abs(sum(v['actual'])-v['G'])<=1e-9
            t.update(real_dt=dt,real_lengths=v['length'],events=v['events'],real_near=[v['actual'][j] for j in (1,4)],
              real_collision=v['actual'][6],correct_mass=prob,unreachable=max(x*z for x in r['range'])<=1e-10,
              both_length_wrong=not any(agree),new_length_error=agree[0] and sign(r['dt_E'])!=sign(dt),
              length_end_ok=agree,minority_flip=not o['right'][2] and prob>.5,kind=v['kind'],support=v['support'],
              s=v['direction'],pred_s=o['pred_s'],mm=v['mm'],real_conflict=v['conflict'])
        tables[key]=quality(table,cold)
    p,b,x=tables.values()
    assert [w['correct'][:3] for w in (p,b,x)]==[[159,159,159],[397,397,400],[52,52,52]]
    focus={k:groups['pairs'][k] for k in ['6','12','37','86','120','133']}
    shared={k:groups['registered'][k] for k in old['summary']['shared']}
    ordered=[v for v in groups['registered'].values() if v['valid'] and v['s']]
    risk=old['summary']['risk'].copy()
    risk['M_conflicts']=sum(v['pred_s']*sign(v['M'])<0 for v in ordered)
    cases={k:v for k,v in groups['registered'].items() if v['valid'] and v['s'] and v['kind'] in ('gain','loss')}
    assert len(cases)==13 and len(ordered)==58 and all(t['s']==t['pred_s'] and not t['support'] for t in cases.values())
    assert sum(t['real_conflict'] for t in ordered)==46 and sum(bool(t['support']) for t in ordered)==2
    tests=dict(primary=p['n']==170 and p['correct'][3]>=162 and p['protected'],
               registered=b['n']==404 and b['correct'][3]>=400 and b['protected'],
               interaction=x['n']==64 and x['correct'][3]*100>=95*64 and all(not h['lost'] for h in x['delta'].values()),
               focus=all(focus[k]['right'][3] for k in ['6','12','37','86']))
    s=dict(tables=tables,focus=focus,shared=shared,risk=risk,tests=tests,ranking_pass=all(tests.values()),
           inherited_arm_errors=old['summary']['errors'],actor_authorized=False,minority_six=focus['6']['minority_flip'])
    return dict(groups=groups,cases=cases,return_order=['P','D','E','M'],prob_order=['negative','tie','positive']),s
