"""T1269. Scoring authorized only after SEAL. No interpolation of unobserved endpoints."""
from t1178_control import *
import math,numpy as np
from collections import Counter
K=R/'t1268_relative_progress'
J=R/'t1267_coherent_reward'
def sg(x):return int(x>1e-10)-int(x< -1e-10)
def detail(real,guess):
    n=len(real);assert n==len(guess)
    z=dict(beats=n,actual=real,pred=guess)
    if n>=2:
        a=real[-1];p=guess[-1]
        z.update(baseline=list(map(abs,a)),error=[abs(x-y) for x,y in zip(a,p)],
                 direction=[sg(x)*sg(y)>0 for x,y in zip(a,p)])
        z['better']=all(z['direction']) and all(x<y for x,y in zip(z['error'],z['baseline']))
    return z
def arm(real,track,pred,cold):
    N=len(real)
    if not N:return detail([],[])
    if cold:
        actual=[[(r[i+3]-r[i+5])-(b[i+5]-b[i+7]) for i in range(2)] for r,b in zip(real,track)]
        def series(v):
            return [[x-v[0][0],y-v[0][1],.5*((x-v[0][0])+(y-v[0][1]))] for x,y in v[:N]]
    else:
        a,b=np.array(real),np.array(track[:N])
        actual=(a[:,3:5]-b[:,5:7])-(a[:,5:7]-b[:,7:9])
        def series(v):
            w=np.asarray(v[:N]);x=w-w[0]
            return np.column_stack((x,x.mean(1))).tolist()
    return detail(series(actual),series(pred))
def contrast(rows,cold):
    n=min(v['beats'] for v in rows)
    def signed(field):
        if not n:return []
        if cold:
            co=[-1,1] if len(rows)==2 else [1,-1,-1,1]
            return [[math.fsum(c*z[field][j][i] for c,z in zip(co,rows)) for i in range(3)] for j in range(n)]
        a=np.array([v[field][:n] for v in rows])
        return (a[1]-a[0] if len(a)==2 else (a[3]-a[2])-(a[1]-a[0])).tolist()
    return detail(signed('actual'),signed('pred'))
def stats(pool,cold):
    rows=[r for r in pool if r['beats']>=2]
    def means(key):
        a=[v[key] for v in rows]
        if cold:return [math.fsum(x)/len(rows) for x in zip(*a)]
        return np.mean(a,axis=0).tolist()
    x,y=means('baseline'),means('error')
    return dict(n=len(rows),before=x,after=y,pass_all=all(b<=a for a,b in zip(x,y)),
                improved=sum(r['better'] for r in rows))
def table(g,cold):
    keys=sorted(k for k,v in g.items() if v.get('complete'))
    if cold:
        sets=[{k for k in keys if sg(g[k]['Q'][i])*sg(g[k]['truth'])>0} for i in range(9)]
        mae=[math.fsum(abs(g[k]['Q'][i]-g[k]['truth']) for k in keys)/len(keys) for i in range(9)]
    else:
        import torch as t
        x=t.tensor([g[k]['Q'] for k in keys],device='cuda',dtype=t.float64)
        y=t.tensor([g[k]['truth'] for k in keys],device='cuda',dtype=t.float64)[:,None]
        ok=((x>1e-10)&(y>1e-10))|((x< -1e-10)&(y< -1e-10))
        sets=[{k for k,f in zip(keys,z) if f} for z in ok.T.tolist()]
        mae=(x-y).abs().mean(0).tolist()
    for k in keys:assert [k in s for s in sets]==g[k]['right']
    delta={name:dict(fixed=sorted(sets[-1]-s),lost=sorted(s-sets[-1])) for name,s in zip('PDEMFHJK',sets)}
    return dict(n=len(keys),total=len(g),correct=list(map(len,sets)),mae=mae,delta=delta,
        wrong=sorted(set(keys)-sets[-1]),missing=sorted(k for k,v in g.items() if not v['valid']),
        short=sorted(k for k,v in g.items() if v['valid'] and not v['complete']),
        protected=not any(z['lost'] for z in delta.values()) and mae[-1]<=min(mae[:-1]),
        coverage=dict(Counter(g[k]['coverage'] for k in keys)),
        tracking=stats((g[k]['tracking'] for k in keys if g[k]['coverage']=='full'),cold))
def score(out,role):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    prev=load(K/(role+'.json'));old=prev['data'];fc=load(out/(tag+'.json'))['data']
    before=load(K/(tag+'.json'))['data']['arms']
    assert set(before)==set(fc['arms'])==set(old['arms'])
    arms={};groups={};tables={}
    for n,v in fc['arms'].items():
        a=old['arms'][n];b=before[n]
        assert v['ten'][1:]==b['ten'][1:]
        track=arm(a['real'],b['track'],v['delta'],cold)
        arms[n]=dict(tracking=track,**{k:a[k] for k in ('safety','roles','first50_fork','mm_fork','lengths','actual_first_absolute','actual_mm')})
    whole=stats((v['tracking'] for v in arms.values()),cold)
    for field,prior in old['groups'].items():
        rows=groups[field]={}
        for key,r in prior.items():
            f=fc['groups'][field][key];ns=f['names']
            assert ns==r['names'] and f['valid']==r['valid']
            z=rows[key]={k:v for k,v in r.items() if k!='path'}
            if not r['valid']:continue
            assert abs(f['L']-r['Q'][-1]-f['ten'][0]+r['K_ten'][0])<=1e-9
            z.update(Q=r['Q']+[f['L']],L_ten=f['ten'],tracking=contrast([arms[n]['tracking'] for n in ns],cold))
            if not r['complete']:continue
            z['right']=r['right']+[sg(f['L'])*sg(r['truth'])>0]
            if r['coverage']=='full':
                assert z['tracking']['beats']==r['lengths'][0]//100
                assert abs(z['tracking']['actual'][-1][2]-r['path']['relative_mm'][1])<1e-9
        t=tables[field]=table(rows,cold)
        base=prev['summary']['tables'][field]
        assert t['correct'][:-1]==base['correct'] and t['missing']==base['missing'] and t['short']==base['short']
    ordered={k:v for k,v in groups['registered'].items() if v['valid'] and v['s']}
    cases={k:v for k,v in ordered.items() if v['kind'] in ('loss','gain')}
    assert sorted(cases)==old['cases'] and len(cases)==13 and len(ordered)==58
    assert all(v['s']==v['pred_s'] and not v['support'] for v in cases.values())
    risk=prev['summary']['risk'].copy()
    risk['L_conflicts']=sum(v['pred_s']*sg(v['Q'][-1])<0 for v in ordered.values())
    assert sum(bool(v['support']) for v in ordered.values())==2 and sum(bool(v['real_conflict']) for v in ordered.values())==46
    for k,pat in [('permit',[True,False]),('reject',[False,True]),('conversion',['front','rear'])]:
        assert sum(v['roles' if k=='conversion' else 'safety']==pat for v in arms.values())==risk[k]
    near=load(J/(role+'.json'))['summary']['near']+[prev['summary']['near']]
    p,r,t=[tables[k] for k in ('pairs','registered','squares')]
    def right(k):return groups['pairs'][k]['right'][-1]
    focus=['F6:T1109-F0003-W1-V0-B2','F6:T1109-F0006-W1-V0-B2','N6:T1109-F0004-W1-V0-B1']
    blocks={k:groups['pairs'][k]['tracking']['better'] for k in ('0','22')}
    tests=dict(primary=p['n']==170 and p['correct'][-1]>=162 and p['protected'],
       registered=r['n']==404 and r['correct'][-1]>=402 and r['protected'],
       interaction=t['n']==64 and t['correct'][-1]*100>=95*64 and all(not o['lost'] for o in t['delta'].values()),
       focus=all(right(k) for k in ('6','12','37','86','94','0','22','53','110')) and all(groups['registered'][k]['right'][-1] for k in focus),
       timeout=sum(right(k) for k in ('0','18','22','102'))>=2,near=near[-1]<=min(near),
       tracking=all(blocks.values()) and whole['pass_all'] and all(v['tracking']['pass_all'] for v in tables.values()),
       both_ordered=right('0') and right('22'))
    return dict(arms=arms,groups=groups,cases=sorted(cases),estimate_order='P D E M F H J K L',
        tracking_mm='left right mean, cumulative less first, common whole beats only'),dict(tables=tables,tests=tests,
        arm_tracking=whole,focus_tracking=blocks,risk=risk,near_FHJK=near,near_L=near[-1],candidate=all(tests.values()),actor_authorized=False)
