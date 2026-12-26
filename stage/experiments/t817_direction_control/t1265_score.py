"""Score after both routes are sealed. T1264 paired motion is the reference."""
from t1263_joint import PRE,sign,math,np,load,R
A=R/'t1261_order_compatibility'
def quality(rows,cold):
    keys=sorted(k for k,v in rows.items() if v.get('complete') and v['valid'])
    if cold:
        right={k:[sign(y)*sign(rows[k]['truth'])>0 for y in rows[k]['G']] for k in keys}
        errors=[math.fsum(abs(rows[k]['truth']-rows[k]['G'][j]) for k in keys)/len(keys) for j in range(6)]
    else:
        import torch as t
        y=t.tensor([rows[k]['G'] for k in keys],device='cuda',dtype=t.float64)
        z=t.tensor([rows[k]['truth'] for k in keys],device='cuda',dtype=t.float64)[:,None]
        ok=((z>1e-10)&(y>1e-10))|((z< -1e-10)&(y< -1e-10))
        right=dict(zip(keys,ok.tolist()));errors=(z-y).abs().mean(0).tolist()
    for k,t in right.items():
        assert rows[k]['old']==t[:5]
        rows[k]['right']=t
    good=[{k for k in keys if right[k][i]} for i in range(6)]
    delta={j:dict(fixed=sorted(good[5]-g),lost=sorted(g-good[5])) for j,g in zip('PDEMF',good)}
    test=all(not v['lost'] for v in delta.values()) and errors[5]<=min(errors[:5])
    m=dict(total=len(rows),n=len(keys),correct=list(map(len,good)),delta=delta,mae=errors,
      wrong=sorted(set(keys)-good[5]),missing=sorted(k for k,v in rows.items() if not v['valid']),
      short=sorted(k for k,v in rows.items() if v['valid'] and not v['complete']),protected=test)
    if 'time' in rows[keys[0]]:
        near=np.asarray([rows[k]['time']['full']['near'] for k in keys])
        m['near_MAE']=np.abs(near[:,:4]-near[:,4:]).mean(0).tolist()
        m['earlier_RD']=sum(abs(rows[k]['time']['full']['rd'][0])>abs(rows[k]['time']['full']['rd'][1])+1e-10 for k in keys)
        m['earlier_FE']=sum(abs(rows[k]['parts'][0])>abs(rows[k]['parts'][1])+abs(rows[k]['parts'][2])+1e-10 for k in keys)
    return m
from t1265_near import LAST,B,D0,resource
from t1243_score import cards
from t1265_time import factors,paired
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
            t.update(truth=o['truth'],G=o['G']+[r['H']],old=o.get('right'),complete=o['complete'])
            if key=='squares':continue
            t['time']=paired(r['names'],paths,o['segments']['all'],cold)
            assert abs(sum(t['parts'])-o['G'][4]+o['G'][2])<=1e-9
            for label in ('kind','support','s','pred_s','mm','real_conflict','real_lengths','events'):t[label]=o[label]
        tables[key]=quality(table,cold)
    p,b,x=tables.values()
    assert [w['correct'][:5] for w in (p,b,x)]==[[159,159,159,160,159],[397,397,400,399,402],[52,52,52,52,51]]
    fixed=['0','10','102','118','120','133','18','22','34']
    focus={k:groups['pairs'][k] for k in sorted(set(fixed)|{'6','12','37','86','94','53','110'})}
    shared={k:groups['registered'][k] for k in prev['summary']['shared']}
    reg2={k:groups['registered'][k] for k in prev['summary']['tables']['registered']['delta']['E']['fixed']}
    assert len(reg2)==2
    ordered=[v for v in groups['registered'].values() if v['valid'] and v['s']]
    risk=prev['summary']['risk'].copy()
    risk['H_conflicts']=sum(v['pred_s']*sign(v['H'])<0 for v in ordered)
    cases={k:v for k,v in groups['registered'].items() if v['valid'] and v['s'] and v['kind'] in ('gain','loss')}
    assert len(cases)==13 and len(ordered)==58 and all(t['s']==t['pred_s'] and not t['support'] for t in cases.values())
    assert sum(t['real_conflict'] for t in ordered)==46 and sum(bool(t['support']) for t in ordered)==2
    mae=np.abs(np.array(errors)).mean(0).tolist()
    recovered=[k for k in fixed if focus[k]['right'][5]]
    def temporal(t):
        u,v,w=t['parts'];a,b=t['time']['full']['rd'][:2]
        return dict(prior_FE=u>abs(v)+abs(w)+1e-10,prior_RD=abs(a)>abs(b)+1e-10)
    evidence={k:temporal(focus[k]) for k in ['53','110']}
    tests=dict(primary=p['n']==170 and p['correct'][5]>=162 and p['protected'],
               registered=b['n']==404 and b['correct'][5]>=402 and b['protected'],
               interaction=x['n']==64 and x['correct'][5]*100>=95*64 and all(not h['lost'] for h in x['delta'].values()),
               focus=all(focus[k]['right'][5] for k in ['6','12','37','86','94','53','110']),
               target=all(focus[k]['right'][5] for k in ('53','110')) and all(v['right'][5] for v in reg2.values()),
               timeout=len(set(recovered)&{'0','18','22','102'})>=2,near=mae[1]<=prev['summary']['F_progress_near_MAE'][1])
    s=dict(tables=tables,focus=focus,shared=shared,risk=risk,tests=tests,ranking_pass=all(tests.values()),
           recovered=recovered,reg2=reg2,evidence=evidence,mechanism=all(all(v.values()) for v in evidence.values()),
           H_progress_near_MAE=mae,actor_authorized=False,ticks=ticks,attributed=decomposed)
    return dict(groups=groups,cases=cases,arms=arm,return_order=['P','D','E','M','F','H'],near_order=['D','E','F','H','real'],
        progress=['D','F','real'],angles_mrad=['yaw','left_steer','right_steer'],
        rd=['carry','increment','other','unexplained'],fe=['carry','increment','other']),s
