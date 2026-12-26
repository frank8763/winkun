"""Postseal reward contrasts, cancellation diagnostics and feasibility certificates."""
from t1267_reward import *
from fractions import Fraction
A=R/'t1261_order_compatibility'
REF=R/'t1265a_sealed_score'
EPS=1e-10
def sign(x):return int(x>EPS)-int(x< -EPS)
def certificate(rows,cold):
    # Strict half-space intersection, never evaluate a tuned forecast.
    constraints=[]
    for key,r in sorted(rows.items()):
        if not r.get('complete') or not any(r['right'][4:6]):continue
        y=sign(r['truth'])
        f,h=[v*y for v in r['Q'][4:6]]
        if min(f,h)>EPS:continue
        assert max(f,h)>EPS
        constraints.append((key,f,h))
    if cold:
        bounds=[float((Fraction(EPS)-Fraction(h))/(Fraction(f)-Fraction(h))) for k,f,h in constraints]
    else:
        bounds=[float(np.divide(EPS-h,f-h)) for k,f,h in constraints]
    lower=[(v,k) for v,(k,f,h) in zip(bounds,constraints) if f>h]
    upper=[(v,k) for v,(k,f,h) in zip(bounds,constraints) if h>f]
    lo,lk=max(lower,default=(0.,None));hi,hk=min(upper,default=(1.,None))
    return dict(lower=lo,above=lk,upper=hi,below=hk,feasible=lo<hi,inequalities=len(bounds),
          bounds={k:dict(sense='gt' if f>h else 'lt',cut=v) for v,(k,f,h) in zip(bounds,constraints)})
def cpu_terms(tab,ns):
    w=[-1.,1.] if len(ns)==2 else [1.,-1.,-1.,1.]
    records=[tab[n] for n in ns]
    return [[math.fsum(k*v[j][l] for k,v in zip(w,records)) for l in range(10)] for j in range(4)]
def cpu_diag(row):
    # terms in [R,F,H,J]. Counterfactual true-term substitution is readout only.
    x=[[v[0],v[6],math.fsum(v[j] for j in (1,2,3,4,5,7,8,9))] for v in row]
    g=x[0];target=sign(math.fsum(g));result=[]
    for p,n,o in x[1:]:
        rest=p+o
        swaps=[g[0]+n+o,p+g[1]+o,p+n+g[2],g[0]+n+g[2]]
        result.append(dict(opposed=sign(n)*sign(rest)<0,cancel=sign(n-g[1])*sign(rest-(g[0]+g[2]))<0,
             substituted=swaps,right=[sign(z)*target==1 for z in swaps],
             component_ok=[sign(a)==sign(b) and sign(a)!=0 for a,b in zip((p,n,o),g)]))
    return x,result
def gpu_terms(tab,sets):
    import torch as t
    idx={k:i for i,k in enumerate(tab)}
    a=t.tensor(list(tab.values()),device='cuda',dtype=t.float64)
    b=t.tensor([[idx[k] for k in ns] for ns in sets],device='cuda')
    w=a[b];term=w[:,1]-w[:,0] if w.shape[1]==2 else w[:,3]-w[:,2]-w[:,1]+w[:,0]
    x=t.stack((term[:,:,0],term[:,:,6],term[:,:,[1,2,3,4,5,7,8,9]].sum(-1)),2)
    p=x[:,1:];g=x[:,0:1];e=p-g
    z=t.cat([p.sum(2,keepdim=True)-e,g.sum(2,keepdim=True)+e[:,:,1:2]],2)
    def s(u):return (u>EPS).int()-(u< -EPS).int()
    opp=s(p[:,:,1])*s(p[:,:,0]+p[:,:,2])<0
    can=s(e[:,:,1])*s(e[:,:,0]+e[:,:,2])<0
    ok=s(z)*s(g.sum(2,keepdim=True))==1;co=s(p)*s(g)==1
    return [(v,(d,[dict(opposed=l,cancel=m,substituted=zz,right=j,component_ok=k)
             for l,m,zz,j,k in zip(u,h,sw,fg,cp)]))
            for v,d,u,h,sw,fg,cp in zip(term.tolist(),x.tolist(),opp.tolist(),can.tolist(),z.tolist(),ok.tolist(),co.tolist())]
def quality(group,cold):
    valid={k:r for k,r in group.items() if r.get('complete')}
    good=[{k for k,r in valid.items() if r['right'][j]} for j in range(7)]
    fixes={s:dict(fixed=sorted(good[-1]-v),lost=sorted(v-good[-1])) for s,v in zip('PDEMFH',good)}
    if cold:mae=[math.fsum(abs(r['Q'][j]-r['truth']) for r in valid.values())/len(valid) for j in range(7)]
    else:mae=np.abs(np.array([r['Q'] for r in valid.values()])-np.array([r['truth'] for r in valid.values()])[:,None]).mean(0).tolist()
    details={}
    for i,s in enumerate('FHJ'):
        before=good[4+i]
        details[s]=dict(opposed=sum(r['diag'][i]['opposed'] for r in valid.values()),
            cancel=sum(r['diag'][i]['cancel'] for r in valid.values()),
            counterfactual=[dict(fixed=sorted(k for k,r in valid.items() if k not in before and r['diag'][i]['right'][j]),
              lost=sorted(k for k,r in valid.items() if k in before and not r['diag'][i]['right'][j])) for j in range(4)])
    return dict(n=len(valid),total=len(group),correct=list(map(len,good)),delta=fixes,wrong=sorted(set(valid)-good[-1]),
        missing=sorted(k for k,v in group.items() if not v['valid']),short=sorted(k for k,v in group.items() if v['valid'] and not v['complete']),
        mae=mae,protected=not any(v['lost'] for v in fixes.values()) and mae[-1]<=min(mae[:-1]),diagnosis=details,alpha=certificate(group,cold))
def score(out,role):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    j=load(out/(tag+'.json'))['data']
    ar=load(A/(role+'.json'))['data']['arms']
    f,h=[load(v/(tag+'.json'))['arms'] for v in (F,H)]
    d=load(DR/(role+'.json'))['data']['arms']
    prior=load(REF/(role+'.json'));old=prior['data']['groups']
    assert len(ar)==672
    bank={};arms={};err=[]
    for n,record in j['arms'].items():
        u=ar[n];r=d[n]
        assert r['valid'] and r['safe'][2]==u['safe'] and r['ends'][2]==u['length']
        bank[n]=[b['ten'] for b in (u,f[n],h[n],record)]
        for b in (u,f[n],h[n],record):assert abs(math.fsum(b['ten'])-b['G'])<=1e-9
        err.append([abs(b['ten'][6]-u['ten'][6]) for b in (f[n],h[n],record)])
        arms[n]=dict(ten=bank[n],real_length=u['length'],actual_end=u['end'],actual_first_absolute=u['first'],actual_mm=u['mm'],
            safety=r['safe'][1:],roles=r['events'][1:],lengths=r['ends'][1:],first50_fork=r['first50'][1:],mm_fork=r['mm'][1:],
            edge=record['edge'],within=record['within'])
    assert len(bank)==610
    groups={};tables={};combined={}
    for key,g in j['groups'].items():
        rows=groups[key]={};keys=sorted(k for k,v in g.items() if v['valid'])
        if not cold:matrix=dict(zip(keys,gpu_terms(bank,[g[k]['names'] for k in keys]),strict=True))
        for k,v in g.items():
            o=old[key][k];ns=v['names'];assert o['valid']==v['valid'] and o['names']==ns
            z=rows[k]=dict(names=ns,valid=v['valid'])
            if not v['valid']:continue
            if cold:
                ten=cpu_terms(bank,ns);x,diag=cpu_diag(ten)
            else:ten,(x,diag)=matrix[k]
            assert max(abs(a-b) for a,b in zip(v['ten'],ten[-1]))<=1e-9
            Q=o['G']+[v['G']];truth=o['truth']
            assert len(Q)==7 and max(abs(math.fsum(t)-u) for t,u in zip(ten,[truth]+Q[4:]))<=1e-9
            assert abs(x[2][1]-x[3][1])<=1e-9
            edge,within=[math.fsum(c*arms[n][l] for c,n in zip([-1,1] if len(ns)==2 else [1,-1,-1,1],ns)) for l in ('edge','within')]
            assert abs(edge+within-(x[3][0]-x[2][0]))<=1e-9
            z.update(complete=o['complete'],Q=Q,truth=truth,ten=ten,PNO=x,diag=diag,edge=edge,within=within,
                lengths=[ar[n]['length'] for n in ns])
            if key!='squares':
                for field in ('s','pred_s','support','kind','real_conflict'):z[field]=o[field]
            if z['complete']:
                z['right']=[sign(q)*sign(truth)==1 for q in Q]
                assert z['right'][:-1]==o['right']
                combined[key+'/'+k]=z
        b=tables[key]=quality(rows,cold);q=prior['summary']['tables'][key]
        assert b['correct'][:6]==q['correct'] and b['short']==q['short'] and b['missing']==q['missing']
    p,r,t=[tables[q] for q in ('pairs','registered','squares')]
    risk=prior['summary']['risk'].copy()
    ordered={k:v for k,v in groups['registered'].items() if v['valid'] and v['s']}
    cases={k:v for k,v in ordered.items() if v['kind'] in ('loss','gain')}
    assert len(ordered)==58 and sum(bool(r['support']) for r in ordered.values())==2 and sum(bool(r['real_conflict']) for r in ordered.values())==46
    assert len(cases)==13 and all(r['s']==r['pred_s'] and not r['support'] for r in cases.values())
    risk.update(J_conflicts=sum(v['pred_s']*sign(v['Q'][-1])<0 for v in ordered.values()),
        role_hits=sum(v['roles'][0]==v['roles'][1] for v in arms.values()),
        exact_hits=sum(v['roles'][0]==v['roles'][1] and v['lengths'][0]==v['lengths'][1] for v in arms.values()),
        clock=[sum(v['first50_fork'][0][w]==v['first50_fork'][1][w] for v in arms.values()) for w in (0,1)])
    for label,fn in [('permit',lambda a:a['safety']==[True,False]),('reject',lambda a:a['safety']==[False,True]),
              ('conversion',lambda a:a['roles']==['front','rear']),('classification',lambda a:a['safety'][0]==a['safety'][1])]:
        assert sum(fn(a) for a in arms.values())==risk[label]
    def ok(key):return groups['pairs'][key]['right'][-1]
    regkeys=['F6:T1109-F0003-W1-V0-B2','F6:T1109-F0006-W1-V0-B2']
    near=np.mean(err,axis=0).tolist()
    keep=all(groups['registered'][k]['right'][-1] for k in regkeys)
    tests=dict(primary=p['n']==170 and p['correct'][-1]>=162 and p['protected'],
       registered=r['n']==404 and r['correct'][-1]>=402 and r['protected'],
       interaction=t['n']==64 and t['correct'][-1]*100>=95*64 and all(not v['lost'] for v in t['delta'].values()),
       focus=all(ok(k) for k in ('6','12','37','86','94','0','22','53','110')) and keep,
       timeout=sum(ok(k) for k in ('0','18','22','102'))>=2,near=near[2]<=min(near[:2]),
       explanation=all(ok(k) for k in ('0','22','53','110')) and keep and all(groups['pairs']['22']['diag'][2]['component_ok'][:2]))
    vals=list(j['arms'].values())
    reset=dict(max_mm=max(v['reset_mm'] for v in vals),clips=sum(v['clips'] for v in vals),edge_clips=sum(v['edge_clips'] for v in vals),
        abs_edge=math.fsum(abs(v['edge']) for v in vals),abs_within=math.fsum(abs(v['within']) for v in vals))
    return dict(arms=arms,groups=groups,cases=sorted(cases),terms='R F H J',estimates='P D E M F H J',substitution='P N O P+O'),dict(
       tables=tables,alpha=certificate(combined,cold),reset=reset,near=near,risk=risk,tests=tests,all_local=all(tests.values()),
       actor_authorized=False)
