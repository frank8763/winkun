"""T1273. Label-side scoring only; inputs from sealed T1269 through T1272A evidence."""
from t1178_control import *
import math,numpy as np
from collections import Counter
V=R/'t1270_rear_axle';L=R/'t1269_rim_velocity'
def sg(x):return int(x>1e-10)-int(x< -1e-10)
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
def check(v,l,w,cold):
    n=v['beats'];assert n==l['beats']==len(w)
    orig=v['series'];out=dict(beats=n,Y=w)
    if not n:return out
    if cold:
        real=[];old=[];turn=[]
        for a,b,c in zip(orig,l['actual'],l['pred'],strict=True):
            assert abs(a[8]-b[2])<1e-9 and abs(a[3]-c[2])<1e-9
            real.append([*b,*a[:3],*a[22:24]])
            old.append([*c,a[3],0.,0.,0.,0.]);turn.append([*c,*a[4:7],0.,0.])
    else:
        a=np.asarray(orig);b=np.asarray(l['actual']);c=np.asarray(l['pred'])
        assert max(abs(a[:,8]-b[:,2]).max(),abs(a[:,3]-c[:,2]).max())<1e-9
        real=np.column_stack([b,a[:,:3],a[:,22:24]]).tolist()
        old=np.column_stack([c,a[:,3],np.zeros((n,4))]).tolist()
        turn=np.column_stack([c,a[:,4:7],np.zeros((n,2))]).tolist()
    out.update(actual=real,L=old,V=turn)
    if n>=2:
        x=real[-1];zero=list(map(abs,x))
        def err(a):
            if cold:return [abs(u-v) for u,v in zip(x,a[-1])]
            return abs(np.subtract(x,a[-1])).tolist()
        e=err(w)
        ok=[sg(u)*sg(v)>0 and b<a for u,v,a,b in zip(x,w[-1],zero,e)]
        out.update(errors=dict(zero=zero,L=err(old),V=err(turn),Y=e),
                   better=all(ok[i] for i in [0,1,2,3,5]),wins=ok)
    return out
def stats(pool,cold):
    rows=[x for x in pool if x['beats']>=2]
    def avg(name):
        r=[q['errors'][name] for q in rows]
        if cold:return [math.fsum(v)/len(r) for v in zip(*r)]
        return np.mean(r,axis=0).tolist()
    agg={k:avg(k) for k in ['zero','L','V','Y']}
    good=[d<=min(a,b,c) for a,b,c,d in zip(*agg.values())]
    return dict(n=len(rows),**agg,pass_all=all(good),passes=good,improved=sum(v['better'] for v in rows))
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
        sets=[{k for k in keys if sg(g[k]['Q'][i])*sg(g[k]['truth'])>0} for i in range(14)]
        mae=[math.fsum(abs(g[k]['Q'][i]-g[k]['truth']) for k in keys)/len(keys) for i in range(14)]
    else:
        import torch as t
        x=t.tensor([g[k]['Q'] for k in keys],device='cuda',dtype=t.float64)
        y=t.tensor([g[k]['truth'] for k in keys],device='cuda',dtype=t.float64)[:,None]
        ok=((x>1e-10)&(y>1e-10))|((x< -1e-10)&(y< -1e-10))
        sets=[{k for k,f in zip(keys,z) if f} for z in ok.T.tolist()]
        mae=(x-y).abs().mean(0).tolist()
    for k in keys:assert [k in s for s in sets]==g[k]['right']
    delta={name:dict(fixed=sorted(sets[-1]-s),lost=sorted(s-sets[-1])) for name,s in zip('PDEMFHJKLVWXB',sets)}
    return dict(n=len(keys),total=len(g),correct=list(map(len,sets)),mae=mae,delta=delta,
        wrong=sorted(set(keys)-sets[-1]),missing=sorted(k for k,v in g.items() if not v['valid']),
        short=sorted(k for k,v in g.items() if v['valid'] and not v['complete']),
        protected=not any(z['lost'] for z in delta.values()) and mae[-1]<=min(mae[:-1]),
        coverage=dict(Counter(g[k]['coverage'] for k in keys)),
        tracking=stats((g[k]['tracking'] for k in keys if g[k]['coverage']=='full'),cold))
def score(out,role):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    prev=load(V/(role+'.json'));old=prev['data'];fc=load(out/(tag+'.json'))['data']
    base=load(L/(role+'.json'))['data']
    past=R/'t1272a_state_readout'
    prior72=load(past/(role+'.json'))
    assert prior72['data']['order']=='PDEMFHJKLVWXB'
    ref72=load(past/(tag+'.json'))['data']
    W=load(R/'t1271_drive_impulse'/(role+'.json'))['summary']
    def compare_w(track,other):
        assert track['n']==other['n']
        track['W']=other['W']
        track['vs_W']=[x<=y for x,y in zip(track['Y'],other['W'])]
        track['pass_all']=track['pass_all'] and all(track['vs_W'])
    assert set(base['arms'])==set(old['arms'])==set(fc['arms'])
    arms={};groups={};tables={};hist=[]
    for n,v in fc['arms'].items():
        a=old['arms'][n];vt=a['tracking'];lt=base['arms'][n]['tracking']
        p=predicted(v['endpoints'],vt['beats'],cold)
        z=check(vt,lt,p,cold);hist+=v['history']
        arms[n]=dict(tracking=z,**{k:a[k] for k in ('safety','roles','first50_fork','mm_fork','lengths','actual_first_absolute','actual_mm')})
    whole=stats((a['tracking'] for a in arms.values()),cold)
    compare_w(whole,W['arm_tracking'])
    assert whole['n']==545 and len(hist)==3050
    saturation=[sum(r['saturated'][k] for r in hist) for k in range(2)]
    obs=dict(intervals=len(hist),torque_limit=saturation,limited_intervals=sum(any(r['saturated']) for r in hist),
          longitudinal_clipped=sum(r['clipped'][0] for r in hist),max_abs_innovation=max(abs(r['innovation']) for r in hist),
          max_abs_common=max(abs(r['common']) for r in hist),mass=hist[0]['mass'],rotor=hist[0]['rotor'],damping=hist[0]['damping'])
    for name in ('positive','negative','free_ms','effective_ms','transitions'):
        obs[name]=[math.fsum(r[name][j] for r in hist) for j in [0,1]]
    for j in (0,1):
        assert obs['positive'][j]+obs['negative'][j]==saturation[j]==305000-obs['free_ms'][j]/2
    obs.update(no_interior=sum(not any(r['free_ms']) for r in hist),max_balance=max(r['residual'] for r in hist),
         max_secant=max(r['secant_error'] for r in hist),mean_abs_linear=math.fsum(abs(r['linear_same_e']) for r in hist)/3050,
         mean_abs_new=math.fsum(abs(r['common']) for r in hist)/3050)
    for field,prior in old['groups'].items():
        rows=groups[field]={}
        for key,r in prior.items():
            f=fc['groups'][field][key];ns=f['names']
            assert ns==r['names'] and f['valid']==r['valid']
            z=rows[key]={k:v for k,v in r.items() if k not in ('tracking','parts')}
            if not r['valid']:continue
            assert abs(f['Y']-r['Q'][-1]-f['ten'][0]+r['V_ten'][0])<=1e-9
            assert max(abs(a-b) for a,b in zip(f['ten'][1:],r['V_ten'][1:]))<=1e-9
            series=signed([arms[n]['tracking']['Y'] for n in ns],cold)
            lt=base['groups'][field][key]['tracking']
            prevrow=prior72['data']['groups'][field][key]
            assert prevrow['names']==ns and prevrow['Q'][:10]==r['Q']
            beats=ref72['groups'][field][key]['beat_progress']
            if cold:
                diff=[[y-u[4],y-u[3]] for y,u in zip(f['beats'],beats,strict=True)]
                def fold(a):return [math.fsum(row[j] for row in a) for j in (0,1)]
            else:
                diff=(np.asarray(f['beats'])[:,None]-np.asarray(beats)[:,[4,3]]).tolist()
                def fold(a):return np.asarray(a).reshape(-1,2).sum(0).tolist()
            assert max(map(abs,diff[0]))<=1e-9
            assert max(abs(a+prevrow['Q'][i]-f['Y']) for a,i in zip(fold(diff),(10,12)))<=1e-9
            z.update(progress_delta=diff,early=fold(diff[1:4]),late=fold(diff[4:]),
                     prefix=fold(diff[:r['tracking']['beats']]),Q=prevrow['Q']+[f['Y']],Y_ten=f['ten'],tracking=check(r['tracking'],lt,series,cold))
            if not r['complete']:continue
            z['right']=prevrow['right']+[sg(f['Y'])*sg(r['truth'])>0]
            if r['coverage']=='full':assert z['tracking']['beats']==r['lengths'][0]//100
        t=tables[field]=table(rows,cold);ref=prior72['summary']['tables'][field]
        assert t['correct'][:-1]==ref['correct'] and t['missing']==ref['missing'] and t['short']==ref['short']
        compare_w(t['tracking'],W['tables'][field]['tracking'])
    ordered={k:v for k,v in groups['registered'].items() if v['valid'] and v['s']}
    cases={k:v for k,v in ordered.items() if v['kind'] in ('loss','gain')}
    assert sorted(cases)==old['cases'] and len(cases)==13 and len(ordered)==58
    assert all(v['s']==v['pred_s'] and not v['support'] for v in cases.values())
    risk=prev['summary']['risk'].copy()
    risk['Y_conflicts']=sum(v['pred_s']*sg(v['Q'][-1])<0 for v in ordered.values())
    assert sum(bool(v['support']) for v in ordered.values())==2 and sum(bool(v['real_conflict']) for v in ordered.values())==46
    for k,pat in [('permit',[True,False]),('reject',[False,True]),('conversion',['front','rear'])]:
        assert sum(v['roles' if k=='conversion' else 'safety']==pat for v in arms.values())==risk[k]
    near=prev['summary']['near_FHJKL']+[prev['summary']['near_V']]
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
       extra=right('118') and groups['registered']['D6:T1109-F0011-W0-V1']['right'][-1] and all(groups['squares'][k]['right'][-1] for k in ['F6:T1109-F0011-W1-V0','F6:T1109-F0012-W1-V0']),
       both_ordered=right('0') and right('22') and right('74'),
       repair=right('8') and right('74') and all(groups['registered'][k]['right'][-1] for k in ['F6:T1109-F0011-W1-V0-B2','F6:T1109-F0012-W1-V0-B2']))
    return dict(arms=arms,groups=groups,progress_columns='Y-W Y-B, early beats 2 to 4, late beat 5 onward, prefix common observed whole beats',cases=sorted(cases),estimate_order='P D E M F H J K L V W X B Y',
        tracking_columns='wheel_left_vs_I wheel_right_vs_I mean body_x_vs_D body_y_vs_D yaw_vs_D left_steer_vs_D right_steer_vs_D',
        units='mm mrad, cumulative minus first whole beat, common prefix only'),dict(tables=tables,tests=tests,
        observations=obs,arm_tracking=whole,focus_tracking=blocks,risk=risk,near_FHJKLV=near,near_Y=near[-1],candidate=all(tests.values()),actor_authorized=False)
