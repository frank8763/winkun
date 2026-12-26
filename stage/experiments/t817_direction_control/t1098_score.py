"""Score frozen models once. Keep action pairs within identical histories."""
import collections,math,json,itertools
import numpy as np
from t1098_fit import O,D,S,x,rows,sha,pins,Path,features,statebasis,actionbasis,norm,design,numpy_risk,events,qdata,clear
def rmse(a):return float(np.sqrt(np.mean(a*a)))
def interval(a):
    a=np.asarray(a)
    rng=np.random.default_rng(1098)
    z=rng.integers(len(a),size=(5000,len(a)))
    return np.quantile(a[z].sum(axis=1)[:,0]/a[z].sum(axis=1)[:,1],[.025,.975]).tolist()
def by_family(rs,n,d):
    c=collections.defaultdict(lambda:[0,0])
    for r,x0,y in zip(rs,n,d):
        f=r['layout_family_id']
        c[f][0]+=int(x0)
        c[f][1]+=int(y)
    return dict(sorted(c.items()))
def rm(a):return {'rmse_mm':rmse(a),'mae_mm':float(abs(a).mean()),'rmse_person_mm':np.sqrt(np.mean(a*a,0)).tolist()}
def predict_q(m,rs):
    state=statebasis(rs)
    v=design(norm(state,m['m'],m['s']))@m['w']*m['gscale']+m['gmean']
    actions=np.array([r['action_normalized'] for r in rs])
    q=v+(actionbasis(actions)-m['center'])@m['beta']
    return q,v
def derivative(m,a):
    d,s=a.T
    b=m['beta']
    u=(1+d)**2/4
    grad=np.array([.5*(1+d)*(b[0]+b[3]*s+b[4]*s**2)+b[5]+2*d*s*s*b[6],
               b[1]+2*s*b[2]+b[3]*u+2*s*u*b[4]+2*s*d*d*b[6]]).T
    return grad/m['gscale']
def pair_stats(rs,q,G):
    idx=collections.defaultdict(dict)
    for i,r in enumerate(rs):idx[r['start_id']][r['branch']]=i
    counts=collections.defaultdict(collections.Counter)
    details=[]
    for name,it in sorted(idx.items()):
        assert len(it)==9 and len({rs[i]['observation_hash'] for i in it.values()})==1
        for b,c in itertools.combinations(range(9),2):
            i,j=it[b],it[c]
            r=rs[i]
            actual=float(G[i]-G[j])
            pred=float(q[i]-q[j])
            outcome='true_tie' if abs(actual)<=1e-10 else 'pred_tie' if abs(pred)<=1e-10 else 'correct' if actual*pred>0 else 'wrong'
            fam=r['layout_family_id']
            groups=['all',fam,'V'+str(r['speed_variant_id'])]
            if c<=4:groups.append('wide+B0')
            if b>=5 or b==0 and c>=5:groups.append('local+B0')
            if rs[i]['label']['end']!=rs[j]['label']['end']:groups.append('different_terminal')
            else:groups.append('same_terminal')
            if rs[i]['label']['end']=='collision' and rs[j]['label']['end']=='collision':
                groups.append('both_collide')
            for g in groups:counts[g][outcome]+=1
            details.append(dict(start=name,b=b,c=c,delta=actual,pred=pred,status=outcome))
    out={}
    for g,v in counts.items():
        n=sum(v.values())-v['true_tie']
        out[g]=dict(n=n,correct=v['correct'],true_tie=v['true_tie'],pred_tie=v['pred_tie'],accuracy=v['correct']/n if n else None)
    out['cluster95']=interval([[v['correct'],v['n']] for k,v in out.items() if k.startswith('T1097-')])
    return out,details
def distance(sup,a):
    cloud=np.array(sup['train_actions'])
    v=np.array([np.linalg.norm(cloud-p,axis=1).min() for p in a])
    return dict(n=len(v),inside=int(sum(v<=sup['d_max'])),fraction=float(np.mean(v<=sup['d_max'])),max=float(v.max()))
def prob(rs,p,base):
    y=events(rs)
    risk=1-p[:,0]
    positive=y>0
    index=np.clip((risk*10).astype(int),0,9)
    ece=sum(abs((risk[index==k]-(y[index==k]>0)).sum()) for k in range(10))/len(rs)
    detected=np.where(risk>=.5,1+np.argmax(p[:,1:],1),0)
    matrix=np.zeros((3,3),dtype=int)
    np.add.at(matrix,(y,detected),1)
    return dict(n=len(rs),events=int(positive.sum()),brier=float(np.mean((risk-positive)**2)),constant_brier=float(np.mean((base-positive)**2)),
        ece=float(ece),confusion=matrix.tolist(),per_cause_brier=[float(np.mean((p[:,j]-(y==j))**2)) for j in [1,2]])
def wilson(s,n):
    z=1.959963984540054
    p=s/n
    return (p+z*z/(2*n)-z*math.sqrt((p*(1-p)+z*z/(4*n))/n))/(1+z*z/n)
def evaluate(g):
    qmod=x.read(O/'q/MODEL.json')
    mod=x.read(O/'risk/MODEL.json')
    cal=x.read(O/'risk/CALIBRATION.json')
    for k,h in cal['models'].items():assert sha(x.ROOT/k)==h
    records=rows()
    dev=[r for r in records if r['split']=='DEVELOPMENT']
    qrows=[r for r in dev if r['decision_index']==5]
    assert len(qrows)==27*9
    q,v=predict_q(qmod,qrows)
    G=qdata(qrows)
    ranks,pairs=pair_stats(qrows,q,G)
    states=[r for r in qrows if r['branch']==0]
    a=np.array([r['query'] for r in states])
    grad=derivative(qmod,a)
    gn=np.linalg.norm(grad,axis=1)
    sup=x.read(D/'support_contract.json')
    cov=distance(sup,a)
    every=distance(sup,[r['query'] for r in dev])
    behavior=distance(sup,[r['action_normalized'] for r in dev])
    qg=dict(error=rmse(q-G)<=rmse(v-G),ranking=ranks['all']['accuracy']>=.95,
             support=min(cov['fraction'],every['fraction'])>=.95,gradient=bool(np.isfinite(gn).all() and gn.min()>0))
    qres=dict(rows=len(G),q_rmse=rmse(q-G),v_rmse=rmse(v-G),mean_rmse=rmse(G-qmod['gmean']),
        normalized_q=rmse(q-G)/qmod['gscale'],normalized_v=rmse(v-G)/qmod['gscale'],pairs=ranks,d_max=sup['d_max'],
        actor_unique=cov,actor_all=every,behavior_all=behavior,gradient_minmax=[float(gn.min()),float(gn.max())],
        gates=qg,passed=all(qg.values()),strict_support=behavior['fraction']==1.)
    known=[r for r in dev if r['label']['y'] is not None]
    full=[r for r in known if r['label']['full']]
    early=[r for r in known if r['decision_index']==5 and not any(r['label']['prior_below'])]
    z=cal['q95']
    mu,sd,p,direct=numpy_risk(mod,full)
    actual=clear(full)
    bound=mu-z*sd
    good=(actual>=bound).all(1)
    permit=(bound>=50).all(1)
    safe=(actual>=50).all(1)
    families=by_family(full,good,np.ones(len(full)))
    pc=prob(full,p,mod['full_rate'])
    pk=prob(known,numpy_risk(mod,known)[2],mod['known_rate'])
    pe=prob(early,numpy_risk(mod,early)[2],mod['known_rate'])
    m,b=rm(mu-actual),rm(direct-actual)
    coverage=float(good.mean())
    wl=wilson(int(good.sum()),len(full))
    rg=dict(rmse=m['rmse_mm']<=b['rmse_mm'],mae=m['mae_mm']<=b['mae_mm'],coverage=coverage>=.95,
        wilson=wl>=.9,brier_full=pc['brier']<=pc['constant_brier'],brier_known=pk['brier']<=pk['constant_brier'],
        ece_full=pc['ece']<=.05,ece_known=pk['ece']<=.05,complete_class_support=0<pc['events']<pc['n'])
    risk=dict(full=pc,known=pk,early_k5=pe,regression=m,direct=b,q95=z,covered=int(good.sum()),coverage=coverage,
         individual_coverage=(actual>=bound).mean(0).tolist(),cluster95=interval(list(families.values())),wilson95_lower=wl,
         joint_family=sum(a==b for a,b in families.values()),families=families,
         safe_complete=int(safe.sum()),retained=int((safe&permit).sum()),false_permit=int((~safe&permit).sum()),
         gates=rg,diagnostic_pass=all(rg.values()),original_comparisons='NOT_ESTIMABLE: no paired lateral-shift intervention and original paired comparator',passed=False)
    groups={}
    for k in ['TRAIN','CALIBRATION','DEVELOPMENT']:
        g.check()
        a0=[r for r in records if r['split']==k]
        start=[r for r in a0 if r['decision_index']==5]
        seen=[r for r in a0 if r['label']['y']!=None]
        base=[r for r in start if r['branch']==0]
        roles=collections.Counter()
        for r in start:
            if r['label']['end']=='collision':
                final=next(v for v in reversed(a0) if v['episode_id']==r['episode_id'])
                roles[final['label']['cause']]+=1
        groups[k]=dict(rows=len(a0),trajectories=len(start),layouts=len(set(r['layout_family_id'] for r in start)),
            terminal=dict(collections.Counter(r['label']['end'] for r in start)),contacts=dict(roles),
            full=sum(r['label']['full'] for r in a0),full_positive=sum(r['label']['full'] and r['label']['y']==1 for r in a0),
            known=len(seen),censored=len(a0)-len(seen),known_positive=sum(r['label']['y'] for r in seen),
            known_cause=dict(collections.Counter(r['label']['cause'] or 'negative' for r in seen)),
            k5_cause=dict(collections.Counter(r['label']['cause'] or 'negative' for r in start)),
            k5_arms={str(j):dict(collections.Counter(r['label']['cause'] or 'negative' for r in start if r['branch']==j)) for j in range(9)})
    out=O/'score'
    out.mkdir()
    x.write(out/'PAIRS.json',pairs)
    x.write(out/'PREDICTIONS.json',dict(q=q.tolist(),v=v.tolist(),gradient=grad.tolist(),qkeys=[r['row_hash'] for r in qrows],
        riskkeys=[r['row_hash'] for r in known],risk=[v.tolist() for v in numpy_risk(mod,known)]))
    result=dict(decision='NO-GO' if not risk['passed'] or not qres['passed'] or not qres['strict_support'] else 'REVIEW_ONLY',
       counts=groups,q=qres,risk=risk,actor_updates=0,actor_optimizer_steps=0,closed_loop_benefit='NOT_MEASURED',
       training_authorized=False,remote='NOT_VERIFIED',holdout_simulated=0,resources=g.stats(),source=sha(Path(__file__)),**x.identity())
    x.write(out/'RESULT.json',result)
    print(json.dumps(result,indent=1))
if __name__=='__main__':
    with x.locked():evaluate(x.Guard())
