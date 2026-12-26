"""Score after both routes are sealed. T1261 segments and T1262 reference only."""
from t1263_joint import PRE,sign,math,np,load,R
A=R/'t1261_order_compatibility'
def quality(rows,cold):
    keys=sorted(k for k,v in rows.items() if v.get('complete') and v['valid'])
    if cold:
        right={k:[sign(y)*sign(rows[k]['truth'])>0 for y in rows[k]['G']] for k in keys}
        errors=[math.fsum(abs(rows[k]['truth']-rows[k]['G'][j]) for k in keys)/len(keys) for j in range(5)]
    else:
        import torch as t
        y=t.tensor([rows[k]['G'] for k in keys],device='cuda',dtype=t.float64)
        z=t.tensor([rows[k]['truth'] for k in keys],device='cuda',dtype=t.float64)[:,None]
        ok=((z>1e-10)&(y>1e-10))|((z< -1e-10)&(y< -1e-10))
        right=dict(zip(keys,ok.tolist()));errors=(z-y).abs().mean(0).tolist()
    for k,t in right.items():
        assert rows[k]['old']==t[:4]
        rows[k]['right']=t
    good=[{k for k in keys if right[k][i]} for i in range(5)]
    delta={j:dict(fixed=sorted(good[4]-g),lost=sorted(g-good[4])) for j,g in zip('PDEM',good)}
    test=all(not v['lost'] for v in delta.values()) and errors[4]<=min(errors[:4])
    m=dict(total=len(rows),n=len(keys),correct=list(map(len,good)),delta=delta,mae=errors,
      wrong=sorted(set(keys)-good[4]),missing=sorted(k for k,v in rows.items() if not v['valid']),
      short=sorted(k for k,v in rows.items() if v['valid'] and not v['complete']),protected=test)
    if 'segments' in rows[keys[0]]:
        m['common_mae']={}
        for key in ['all','first','later']:
            y=np.asarray([rows[k]['segments'][key]['flow'] for k in keys if rows[k]['segments'][key] is not None])
            m['common_mae'][key]=dict(n=len(y),mae=np.abs(y[:,:3]-y[:,3:4]).mean(0).tolist())
    return m
from t1264_flow import LAST,B,D0,resource
from t1243_score import cards
from t1264_attribution import factors,paired
def score(src,out,role,parallel):
    cold=role=='INDEPENDENT'
    assert (out/'SEAL.json').is_file()
    f=load(out/('FORECAST.json' if cold else 'MAIN_FORECAST.json'))
    prev=load(LAST/(role+'.json'));old=prev['data']['groups']
    actual=load(A/(role+'.json'))['data']['arms']
    book=cards(src);d=load(D0/'FORECAST.json')['records'];people=load(B/'FORECAST.json')['predictions']
    jobs=[];paths={};arm={};ticks=0;decomposed=0;errors=[]
    for n,(k,folder) in sorted(src['tasks'].items()):
        v=f['arms'][n]
        if v['valid']:jobs.append((n,k,folder,book[n],v['start'],d[n]['last'],v['stop'],people[n]['people'],v['goal']))
    raw={n:v for part in parallel(out,role,cold,jobs,True) for n,v in part.items()}
    for j,job in enumerate(jobs):
        if j%10==0:resource(out)
        n,k=job[:2];z,(N,sums)=raw.pop(n)
        m=z if cold else factors(z,False)
        row=actual[n];a=f['arms'][n]
        assert row['length']==N and max(abs(sums[j]-row['ten'][i]) for j,i in enumerate([0,6]))<=1e-9
        assert len(m)-1==min(N,a['stop'])
        paths[n]=m;decomposed+=len(m)-1;ticks+=k*100+N
        err=[a['ten'][i]-sums[j] for j,i in enumerate([0,6])]
        arm[n]=dict(real=N,D=a['stop'],common=len(m)-1,errors=err,
                    D_first=d[n]['case']['first50'],D_mm=d[n]['case']['mm'],real_mm=row['mm'],real_first=row['first'])
        errors.append(err)
    assert not raw and ticks==907121 and len(paths)==610
    groups={};tables={}
    for key,field in [('pairs','orders'),('registered','registered'),('squares','squares')]:
        table=groups[key]={}
        for k,r in f['groups'][field].items():
            o=old[key][k];assert r['names']==o['names'] and r['valid']==o['valid']
            t=table[k]=r.copy()
            if not r['valid']:continue
            t.update(truth=o['truth'],G=o['G']+[r['F']],old=o.get('right'),complete=o['complete'])
            if key=='squares':continue
            t['segments']=paired(r['names'],paths)
            for label in ('kind','support','s','pred_s','mm','real_conflict','real_lengths','events'):t[label]=o[label]
        tables[key]=quality(table,cold)
    p,b,x=tables.values()
    assert [w['correct'][:4] for w in (p,b,x)]==[[159,159,159,160],[397,397,400,399],[52,52,52,52]]
    fixed=prev['summary']['tables']['pairs']['wrong_everywhere']
    focus={k:groups['pairs'][k] for k in sorted(set(fixed)|{'6','12','37','86','94'})}
    shared={k:groups['registered'][k] for k in prev['summary']['shared']}
    ordered=[v for v in groups['registered'].values() if v['valid'] and v['s']]
    risk=prev['summary']['risk'].copy()
    risk['F_conflicts']=sum(v['pred_s']*sign(v['F'])<0 for v in ordered)
    cases={k:v for k,v in groups['registered'].items() if v['valid'] and v['s'] and v['kind'] in ('gain','loss')}
    assert len(cases)==13 and len(ordered)==58 and all(t['s']==t['pred_s'] and not t['support'] for t in cases.values())
    assert sum(t['real_conflict'] for t in ordered)==46 and sum(bool(t['support']) for t in ordered)==2
    inherited=prev['summary']['inherited_arm_errors']
    mae=np.abs(np.array(errors)).mean(0).tolist()
    recovered=[k for k in fixed if focus[k]['right'][4]]
    tests=dict(primary=p['n']==170 and p['correct'][4]>=162 and p['protected'],
               registered=b['n']==404 and b['correct'][4]>=400 and b['protected'],
               interaction=x['n']==64 and x['correct'][4]*100>=95*64 and all(not h['lost'] for h in x['delta'].values()),
               focus=all(focus[k]['right'][4] for k in ['6','12','37','86','94']),
               timeout=len(set(recovered)&{'0','18','22','102'})>=2,near=mae[1]<=inherited['proximity'][1])
    s=dict(tables=tables,focus=focus,shared=shared,risk=risk,tests=tests,ranking_pass=all(tests.values()),
           recovered=recovered,inherited=inherited,F_progress_near_MAE=mae,actor_authorized=False,ticks=ticks,attributed=decomposed)
    return dict(groups=groups,cases=cases,arms=arm,return_order=['P','D','E','M','F'],flow_order=['D','E','F','real'],
       progress=['longitudinal','lateral','residual'],near=['longitudinal','lateral','yaw','people','residual'],
       motion=['longitudinal_mm','lateral_mm','yaw_mrad','left_steer_mrad','right_steer_mrad']),s
