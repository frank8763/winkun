"""Outcome module. Called only after the two forecasts are sealed."""
from t1178_control import *
from collections import Counter
import math,numpy as np
K=R/'t1268_relative_progress'
L=R/'t1269_rim_velocity'
U=R/'t1266_fork_endpoints'
def sg(x):return int(x>1e-10)-int(x< -1e-10)
def wrap(x):return math.remainder(x,2000*math.pi)
def scalar(real,end,k,b,v):
    rows=[]
    for j,(r,h,t) in enumerate(zip(real,end,k)):
        d=b['D'][j+1];i=b['I'][j+1]
        x,y,body,l,rw,u,w=r
        _,_,ix,iy,ib,il,ir,iu,iw,_=t
        assert max(abs(h[0]-x),abs(h[1]-y),abs(i[0]-ix),abs(i[1]-iy))<=1e-9
        nom=(u+w-iu-iw)/2;rotation=(w-u-iw+iu)/.54
        mean=(l+rw-il-ir)/2;diff=(rw-l-ir+il)/.54
        body-=ib
        dx=[nom,mean-nom,body-mean,x-ix-body,ix-d[0]]
        yaw=wrap(h[2]-d[2]);reset=wrap(i[2]-d[2])
        da=[rotation,diff-rotation,yaw-reset-diff,reset]
        rows.append([x-d[0],y-d[1],yaw,v['L_mm'][j],*v['change'][j],*dx,*da,*v['factors'][j],
                     h[3]-d[3],h[4]-d[4]])
    if not rows:return []
    result=[]
    for r in rows:
        z=[u-w for u,w in zip(r,rows[0])]
        z[2]=wrap(z[2]);z[14]=z[2]-z[12]-z[13]-z[15]
        result.append(z)
    return result
def vector(real,end,k,b,v):
    n=len(real)
    if not n:return []
    def angle(r):return 1000*np.arctan2(np.sin(r*.001),np.cos(r*.001))
    a=np.asarray(real);r=np.asarray(end);q=np.asarray(k[:n])
    d=np.asarray(b['D'][1:n+1]);i=np.asarray(b['I'][1:n+1])
    assert max(abs(r[:,:2]-a[:,:2]).max(),abs(i[:,:2]-q[:,2:4]).max())<=1e-9
    mat=np.array([[.5,-1/.54],[.5,1/.54]])
    wh=(a[:,3:5]-q[:,5:7])@mat;cmd=(a[:,5:7]-q[:,7:9])@mat
    slip=wh-cmd
    observed=r-d;observed[:,2]=angle(observed[:,2])
    reset=i-d;reset[:,2]=angle(reset[:,2])
    body=a[:,2]-q[:,4]
    x=np.column_stack([cmd[:,0],slip[:,0],body-wh[:,0],r[:,0]-i[:,0]-body,reset[:,0]])
    yaw=np.column_stack([cmd[:,1],slip[:,1],observed[:,2]-reset[:,2]-wh[:,1],reset[:,2]])
    rows=np.column_stack([observed[:,:3],v['L_mm'][:n],v['change'][:n],x,yaw,v['factors'][:n],observed[:,3:5]])
    z=rows-rows[0]
    z[:,2]=angle(z[:,2]);z[:,14]+=z[:,2]-z[:,12:16].sum(1)
    return z.tolist()
def describe(rows):
    n=len(rows);z=dict(beats=n,series=rows)
    for r in rows:
        assert len(r)==24 and max(abs(r[0]-sum(r[7:12])),abs(r[2]-sum(r[12:16])),
              abs(r[4]-sum(r[16:19])),abs(r[5]-sum(r[19:22])))<=1e-9
    if n>=2:
        r=rows[-1];zero=list(map(abs,r[:3]));old=[abs(r[0]-r[3]),*zero[1:]]
        err=[abs(a-b) for a,b in zip(r[:3],r[4:7])]
        better=all(sg(r[i])*sg(r[4+i])==1 and err[i]<min(zero[i],old[i]) for i in (0,2))
        z.update(zero=zero,L=old,V=err,better=better)
    return z
def stats(pool,cold):
    rows=[r for r in pool if r['beats']>=2]
    def means(key):
        a=[v[key] for v in rows]
        if cold:return [math.fsum(x)/len(rows) for x in zip(*a)]
        return np.mean(a,axis=0).tolist()
    x,y,z=map(means,['zero','L','V'])
    return dict(n=len(rows),zero=x,L=y,V=z,pass_all=all(c<=min(a,b) for a,b,c in zip(x,y,z)),
                improved=sum(r['better'] for r in rows))
def signed(vals,cold):
    if cold:
        co=[-1,1] if len(vals)==2 else [1,-1,-1,1]
        return [[math.fsum(c*z for c,z in zip(co,col)) for col in zip(*batch)] for batch in zip(*vals)]
    n=min(map(len,vals))
    if not n:return []
    a=np.stack([v[:n] for v in vals])
    return (a[1]-a[0] if len(vals)==2 else (a[3]-a[2])-(a[1]-a[0])).tolist()
def table(g,cold):
    keys=sorted(k for k,v in g.items() if v.get('complete'))
    if cold:
        sets=[{k for k in keys if sg(g[k]['Q'][i])*sg(g[k]['truth'])>0} for i in range(10)]
        mae=[math.fsum(abs(g[k]['Q'][i]-g[k]['truth']) for k in keys)/len(keys) for i in range(10)]
    else:
        import torch as t
        x=t.tensor([g[k]['Q'] for k in keys],device='cuda',dtype=t.float64)
        y=t.tensor([g[k]['truth'] for k in keys],device='cuda',dtype=t.float64)[:,None]
        ok=((x>1e-10)&(y>1e-10))|((x< -1e-10)&(y< -1e-10))
        sets=[{k for k,f in zip(keys,z) if f} for z in ok.T.tolist()]
        mae=(x-y).abs().mean(0).tolist()
    for k in keys:assert [k in s for s in sets]==g[k]['right']
    delta={name:dict(fixed=sorted(sets[-1]-s),lost=sorted(s-sets[-1])) for name,s in zip('PDEMFHJKL',sets)}
    return dict(n=len(keys),total=len(g),correct=list(map(len,sets)),mae=mae,delta=delta,
        wrong=sorted(set(keys)-sets[-1]),missing=sorted(k for k,v in g.items() if not v['valid']),
        short=sorted(k for k,v in g.items() if v['valid'] and not v['complete']),
        protected=not any(z['lost'] for z in delta.values()) and mae[-1]<=min(mae[:-1]),
        coverage=dict(Counter(g[k]['coverage'] for k in keys)),
        tracking=stats((g[k]['tracking'] for k in keys if g[k]['coverage']=='full'),cold))
def score(out,role):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    prev=load(L/(role+'.json'));old=prev['data'];fc=load(out/(tag+'.json'))['data']
    ka=load(K/(tag+'.json'))['data']['arms'];real=load(K/(role+'.json'))['data']['arms']
    pred=load(U/(tag+'.json'))['data']['arms'];ref=load(U/(role+'.json'))['data']['actual']
    assert set(pred)==set(ref)==set(fc['arms'])==set(old['arms'])==set(ka)==set(real)
    arms={};groups={};tables={}
    for n,v in fc['arms'].items():
        a=old['arms'][n];actual=real[n]['real'];u=ref[n]
        assert len(actual)==len(u)==a['tracking']['beats'] and v['ten'][1:]==ka[n]['ten'][1:]
        rows=(scalar if cold else vector)(actual,u,ka[n]['track'],pred[n],v)
        for x,y in zip(rows,a['tracking']['actual'],strict=True):
            assert abs(x[8]-y[2])<=1e-9 and abs(x[13]-(y[1]-y[0])/.54)<=1e-9
        arms[n]=dict(tracking=describe(rows),**{k:a[k] for k in ('safety','roles','first50_fork','mm_fork','lengths','actual_first_absolute','actual_mm')})
    whole=stats((v['tracking'] for v in arms.values()),cold)
    assert whole['n']==545
    for field,prior in old['groups'].items():
        rows=groups[field]={}
        for key,r in prior.items():
            f=fc['groups'][field][key];ns=f['names']
            assert ns==r['names'] and f['valid']==r['valid']
            z=rows[key]={k:v for k,v in r.items() if k!='tracking'}
            if not r['valid']:continue
            assert abs(f['V']-r['Q'][-1]-f['ten'][0]+r['L_ten'][0])<=1e-9
            assert abs(f['V']-r['Q'][-2]-sum(f['parts']))<=1e-9
            contrast=signed([arms[n]['tracking']['series'] for n in ns],cold)
            assert len(contrast)==r['tracking']['beats']
            z.update(Q=r['Q']+[f['V']],V_ten=f['ten'],parts=f['parts'],tracking=describe(contrast))
            if not r['complete']:continue
            z['right']=r['right']+[sg(f['V'])*sg(r['truth'])>0]
            if r['coverage']=='full':assert z['tracking']['beats']==r['lengths'][0]//100
        t=tables[field]=table(rows,cold);base=prev['summary']['tables'][field]
        assert t['correct'][:-1]==base['correct'] and t['missing']==base['missing'] and t['short']==base['short']
        assert t['tracking']['n']==base['tracking']['n']
    ordered={k:v for k,v in groups['registered'].items() if v['valid'] and v['s']}
    cases={k:v for k,v in ordered.items() if v['kind'] in ('loss','gain')}
    assert sorted(cases)==old['cases'] and len(cases)==13 and len(ordered)==58
    assert all(v['s']==v['pred_s'] and not v['support'] for v in cases.values())
    risk=prev['summary']['risk'].copy()
    risk['V_conflicts']=sum(v['pred_s']*sg(v['Q'][-1])<0 for v in ordered.values())
    assert sum(bool(v['support']) for v in ordered.values())==2 and sum(bool(v['real_conflict']) for v in ordered.values())==46
    for k,pat in [('permit',[True,False]),('reject',[False,True]),('conversion',['front','rear'])]:
        assert sum(v['roles' if k=='conversion' else 'safety']==pat for v in arms.values())==risk[k]
    near=prev['summary']['near_FHJK']+[prev['summary']['near_L']]
    p,r,t=[tables[k] for k in ('pairs','registered','squares')]
    def right(k):return groups['pairs'][k]['right'][-1]
    focus=['F6:T1109-F0003-W1-V0-B2','F6:T1109-F0006-W1-V0-B2','N6:T1109-F0004-W1-V0-B1']
    blocks={k:groups['pairs'][k]['tracking']['better'] for k in ('0','22','74')}
    tests=dict(primary=p['n']==170 and p['correct'][-1]>=162 and p['protected'],
       registered=r['n']==404 and r['correct'][-1]>=402 and r['protected'],
       interaction=t['n']==64 and t['correct'][-1]*100>=95*64 and all(not o['lost'] for o in t['delta'].values()),
       focus=all(right(k) for k in ('6','12','37','86','94','0','22','53','110')) and all(groups['registered'][k]['right'][-1] for k in focus),
       timeout=sum(right(k) for k in ('0','18','22','102'))>=2,near=near[-1]<=min(near),
       tracking=all(blocks.values()) and whole['pass_all'] and all(v['tracking']['pass_all'] for v in tables.values()),
       both_ordered=right('0') and right('22') and right('74'),
       previous_mechanism=prev['summary']['tests']['tracking'],
       repair=right('8') and right('74') and all(groups['registered'][k]['right'][-1] for k in ['F6:T1109-F0011-W1-V0-B2','F6:T1109-F0012-W1-V0-B2']))
    return dict(arms=arms,groups=groups,cases=sorted(cases),estimate_order='P D E M F H J K L V',
        tracking_columns='RDx RDy RDyaw Lx Vx Vy Vyaw commandX trackingX bodyMinusWheel forkMinusBody IDx commandYaw trackingYaw turnResidual IDyaw commonX turnX couplingX commonY turnY couplingY steerLeft steerRight',units='mm mrad, endpoints minus first, common prefix only',progress_parts='common turn coupling, V minus K'),dict(tables=tables,tests=tests,
        arm_tracking=whole,focus_tracking=blocks,risk=risk,near_FHJKL=near,near_V=near[-1],candidate=all(tests.values()),actor_authorized=False)
