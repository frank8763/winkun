"""T1277. Front and rear constraints evaluated on the original TRAIN masks."""
from t1178_control import *
import math,numpy as np
from collections import Counter
PRE=R/'t1273_clipped_impulse'
ZREF=R/'t1276_servo_response'
AX=R/'t1270_rear_axle'
ORDER='PDEMFHJKLVWXBYZANU'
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
       full12=[k for k in keys if rows[k]['coverage']=='full' and rows[k]['observed_beats']>=12],
       body_dominant=[k for k in keys if rows[k].get('dominant') and rows[k]['coverage']=='full'])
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
    result=dict(beats=n,U=pred)
    if not n:return result
    real=ref['actual'];result.update(actual=real)
    same=[6,7]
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
    prev={k:ref[k] for k in ('zero','L','V','W','Y','A','N')}
    same=[6,7]
    assert all(vals[j]==prev['Y'][j] for j in same)
    passed=[v<=min(x[j] for x in prev.values()) for j,v in enumerate(vals)]
    return dict(n=len(pool),U=vals,**prev,passed=passed,pass_all=all(passed),improved=sum(q['better'] for q in pool))
def decompose(parts,track,ref,proj,cold):
    # Each of the two errors is a body, residual and command component in mm.
    n=track['beats']
    assert n==len(ref)==len(proj)
    if not n:return []
    if cold:
        rows=[]
        for j,r in enumerate(ref):
            b,d,m,h=parts[j];target=track['actual'][j];u=proj[j]
            a=m-target[2];f=h-(target[1]-target[0])/2
            rows.append([a,b-sum(r[7:10]),m-b+r[9],r[7],
               f,d-.27*sum(r[12:15]),h-d+.27*r[14],.27*r[12],
               a-f,a+f,u[2]-target[2],.5*(u[1]-u[0]-target[1]+target[0]),
               u[6]-target[6],u[7]-target[7],u[3]-target[3],u[5]-target[5]])
    else:
        r=np.array(ref);u=np.array(proj);t=np.array(track['actual'])
        b,d,m,h=np.array(parts[:n]).T
        l=m-h-t[:,0];k=m+h-t[:,1]
        body=b-(r[:,0]-r[:,10]-r[:,11])
        turn=d-(r[:,2]-r[:,15])*.27
        delta=u-t
        rows=np.column_stack(((k+l)/2,body,m-b+r[:,9],r[:,7],(k-l)/2,turn,h-d+.27*r[:,14],.27*r[:,12],
           l,k,delta[:,:2].mean(1),(delta[:,1]-delta[:,0])/2,delta[:,6:8],delta[:,3],delta[:,5])).tolist()
    for j,x in enumerate(rows):
        assert abs(x[0]-sum(x[1:4]))<1e-9 and abs(x[4]-sum(x[5:8]))<1e-9
        assert max(abs(x[8+i]-track['Y'][j][i]+track['actual'][j][i]) for i in (0,1))<1e-9
    return rows
def evaluate(v,parts,track,ref,proj,cold):
    z=v['modes']=decompose(parts,track,ref,proj,cold)
    if len(z)<2:return
    truth=track['actual'][-1];previous=track['Y'][-1];new=proj[-1]
    def view(x):return [x[0],x[1],x[2],(x[1]-x[0])*.5,x[3],x[5]]
    v['joint']=[sg(x)*sg(u)>0 and abs(x-u)<abs(x-y) for x,y,u in zip(view(truth),view(previous),view(new))]
    if len(z)<12:return
    w=[x-y for x,y in zip(z[11],z[6])] if cold else np.subtract(z[11],z[6]).tolist()
    v['window']=w
    v['dominant']=(abs(z[11][8])>abs(z[6][8]) and abs(z[11][9])>abs(z[6][9])
        and abs(w[0])>abs(w[4]) and sg(w[0])*sg(w[1])>0 and abs(w[1])>abs(w[2])+abs(w[3]))
def score(out,role):
    cold=role=='INDEPENDENT'
    fc=load(out/('FORECAST.json' if cold else 'MAIN_FORECAST.json'))
    old=load(ZREF/(role+'.json'));summary=old['summary'];old=old['data']
    prev=load(PRE/(role+'.json'));orig=prev['data'];ref=prev['summary']
    assert old['order']==ORDER[:-1] and set(fc['data']['arms'])==set(orig['arms'])
    axle=load(AX/(role+'.json'))['data']
    arms={}
    for n,rec in sorted(fc['data']['arms'].items()):
        track=orig['arms'][n]['tracking']
        arms[n]=motion(track,predicted(rec['endpoints'],track['beats'],cold),cold)
        evaluate(arms[n],rec['parts'],track,axle['arms'][n]['tracking']['series'],arms[n]['U'],cold)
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
            assert abs(a['Q'][-1]-b['N'])<=1e-9 and 0<=n<=len(parts)
            track=orig['groups'][field][key]['tracking']
            assert n==track['beats']
            pred=signed([arms[k]['U'] for k in a['names']],cold)
            def interval(i,j):
                if cold:return [x-y for x,y in zip(parts[j-1],parts[i-1])]
                return np.subtract(parts[j-1],parts[i-1]).tolist()
            v.update(complete=a['complete'],coverage=a['coverage'],truth=a['truth'],Q=a['Q']+[b['U']],
                 lengths=a['lengths'],observed_beats=n,end=parts[-1],predicted_window=interval(7,12),
                 prefix=parts[n-1] if n else None,tracking=motion(track,pred,cold))
            evaluate(v,parts,track,axle['groups'][field][key]['tracking']['series'],pred,cold)
            if field!='squares':
                v.update({k:a[k] for k in ('s','pred_s','kind','support','real_conflict')})
            if not a['complete']:continue
            v['right']=a['right']+[sg(a['truth'])*sg(b['U'])>0]
        u=tables[field]=table(g,cold);p=summary['tables'][field]
        assert u['correct'][:-1]==p['correct'] and u['missing']==p['missing'] and u['short']==p['short']
        assert max(abs(i-j) for i,j in zip(u['mae'][:-1],p['mae']))<=1e-9
        assert u['changes_WY']==p['changes_WY']
        u['tracking']=stats((g[k]['tracking'] for k in sorted(g) if g[k].get('complete') and g[k]['coverage']=='full'),summary['tables'][field]['tracking'],cold)
    ordered={k:v for k,v in groups['registered'].items() if v['valid'] and v['s']}
    cases={k:v for k,v in ordered.items() if v['kind'] in ('loss','gain')}
    assert sorted(cases)==old['cases'] and len(cases)==13 and len(ordered)==58
    risk=summary['risk'].copy()
    risk.update(U_conflicts=sum(sg(v['Q'][-1])*v['pred_s']<0 for v in ordered.values()))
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
    chosen=[groups['pairs']['22'],groups['pairs']['110'],groups['squares']['F6:T1109-F0012-W1-V0']]
    mechanism=all(v.get('dominant',False) and v['coverage']=='full' for v in chosen)
    tests['coupled_motion']=all(all(v.get('joint',[False])) and v['coverage']=='full' for v in chosen)
    assert sum(x['length']-100 for x in fc['data']['arms'].values())==677400
    return dict(arms=arms,groups=groups,order=ORDER,cases=sorted(cases),columns=fc['columns'],
        mode_columns='Y mean_error body residual command; Y half_error body residual command; Y left_error right_error; U mean_error half_error steerL steerR x yaw errors (mm, mrad), beat j minus first',
        track_columns=orig['tracking_columns']),dict(tables=tables,tests=tests,body_hypothesis=mechanism,
        max_normal=max(x['normal'] for x in fc['data']['arms'].values()),
        risk=risk,near=summary['near'],arm_tracking=whole,candidate=all(tests.values()),actor_authorized=False)
