"""T1278. Same-pose proximity evaluated on the original TRAIN masks."""
from t1178_control import *
import math,numpy as np
from collections import Counter
PRE=R/'t1277_front_constraint'
HIST=R/'t1261_order_compatibility'
FOUR=R/'t1264_motion_return'
ORDER='PDEMFHJKLVWXBYZANUC'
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
       coverage=dict(Counter(rows[k]['coverage'] for k in keys)),changes_WY=flips,)
COL='P_real near_real P_clock P_active near_clock near_active old_near_error new_near_error E_minus_H x y yaw P_error'
def beat(z,t,cold):
    a=np.arange(len(z))<len(t)
    v=np.zeros((len(z),2));v[a]=t[:,[0,6]]
    if cold:
        s,p,n,h,c=z[:,:5].T
        f=np.column_stack([v,(s-a)*p,a*p-v[:,0],(s-a)*n,a*n-v[:,1],h-v[:,1],c-v[:,1],z[:,5:],s*p-v[:,0]])
        return [[math.fsum(row) for row in b.T] for b in f.reshape(-1,100,13)]
    import torch as T
    def gpu(x):return T.tensor(x,dtype=T.float64,device='cuda')
    x=gpu(z);w=gpu(v);masked=x[:,1:3]*gpu(a)[:,None]
    pred=x[:,1:3]*x[:,:1]
    c=pred-masked;u=masked-w
    y=T.cat([w,T.stack((c,u),2).flatten(1),x[:,3:5]-w[:,1:2],x[:,5:],pred[:,:1]-w[:,:1]],1)
    return y.reshape(-1,100,13).sum(1).cpu().tolist()
def wrap(b,cold):
    def agg(batch):
        return [math.fsum(r) for r in zip(*batch)] if cold else np.sum(batch,0).tolist()
    for r in b:
        assert max(abs(r[2]+r[3]-r[12]),abs(r[4]+r[5]-r[7]),abs(sum(r[8:12])-r[7]+r[6]))<1e-9
    def peak(j):
        x=[abs(v[j]) for v in b];m=max(x)
        return 0 if m<=1e-10 else next(i+1 for i,y in enumerate(x) if m-y<=1e-10)
    return dict(beats=b,full=agg(b),first=b[0],prefix7=agg(b[:7]),tail=agg(b[7:]),peak=[peak(i) for i in [6,7,12]])
def score(out,role):
    from t1261_control import parallel
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    src=load(out/'REGISTRATION.json')['source'];fc=load(out/(tag+'.json'))['data']
    old=load(PRE/(role+'.json'));summary=old['summary'];old=old['data']
    historic=load(HIST/(role+'.json'))['data']['arms']
    four=load(FOUR/(role+'.json'))['summary']
    base=[four['inherited']['proximity'][1],four['F_progress_near_MAE'][1],summary['near']]
    assert old['order']==ORDER[:-1] and set(old['arms'])==set(fc['arms'])
    arr=np.load(out/(tag+'_DELTA.npy'),mmap_mode='r')
    jobs=[(n,*src['tasks'][n]) for n in sorted(fc['arms'])]
    tab={k:v for rows in parallel(out,role,cold,jobs,True) for k,v in rows.items()}
    arms={};ticks_count=0
    for i,(n,k,path) in enumerate(jobs):
        if i%36==0:resource_local(out)
        r,t=tab[n];q=fc['arms'][n];s=q['start']
        assert r['length']==historic[n]['length'] and r['steps']==len(t)+100*k
        assert max(abs(x-y) for x,y in zip(r['ten'],historic[n]['ten']))<1e-9
        z=arr[s:s+q['length']];v=arms[n]=wrap(beat(z,t,cold),cold);w=v['full']
        assert max(abs(w[7]-q['ten'][6]+r['ten'][6]),abs(w[6]-q['H']+r['ten'][6]),abs(w[12]-q['ten'][0]+r['ten'][0]))<1e-9
        v.update(observed=r,ten=q['ten'],G=q['G']);ticks_count+=r['steps']
    assert len(arms)==610
    mae=math.fsum(abs(v['full'][7]) for v in arms.values())/610 if cold else float(np.mean([abs(v['full'][7]) for v in arms.values()]))
    assert abs(sum(abs(v['full'][6]) for v in arms.values())/610-base[2])<1e-9
    groups={};tables={}
    for field,rows in old['groups'].items():
        g=groups[field]={}
        for k,o in rows.items():
            h=fc['groups'][field][k];ns=h['names']
            assert ns==o['names'] and h['valid']==o['valid']
            v=g[k]={j:o[j] for j in ('names','valid','complete','truth','coverage','lengths','observed_beats','s','pred_s','kind','real_conflict','support') if j in o}
            if not h['valid']:continue
            assert abs(o['Q'][-1]-h['U'])<1e-9
            co=[-1,1] if len(ns)==2 else [1,-1,-1,1]
            def contrast(seq):
                if cold:return [math.fsum(a*y for a,y in zip(co,col,strict=True)) for col in zip(*seq,strict=True)]
                z=np.array(seq);return (z[1]-z[0] if len(seq)==2 else (z[3]-z[2])-(z[1]-z[0])).tolist()
            real=contrast([arms[n]['observed']['ten'] for n in ns])
            b=[contrast(q) for q in zip(*(arms[n]['beats'] for n in ns),strict=True)]
            v.update(**wrap(b,cold),Q=o['Q']+[h['C']],real=real,ten=h['ten'])
            w=v['full'];ch=h['C']-h['U']
            assert max(abs(sum(real)-v['truth']),abs(w[6]+ch-w[7]),abs(w[7]-h['ten'][6]+real[6]),abs(w[12]-h['ten'][0]+real[0]))<1e-9
            v['dominant']=sg(ch)*sg(w[6])<0 and abs(ch)>abs(w[7])
            if v['complete']:v['right']=o['right']+[sg(v['truth'])*sg(h['C'])>0]
        u=tables[field]=table(g,cold);p=summary['tables'][field]
        assert u['correct'][:-1]==p['correct'] and u['missing']==p['missing'] and u['short']==p['short']
        assert max(abs(i-j) for i,j in zip(u['mae'][:-1],p['mae']))<1e-9
    ordered={k:v for k,v in groups['registered'].items() if v['valid'] and v['s']}
    cases={k:v for k,v in ordered.items() if v['kind'] in ('loss','gain')}
    assert sorted(cases)==old['cases'] and len(cases)==13 and len(ordered)==58
    risk=summary['risk'].copy()
    risk.update(C_conflicts=sum(sg(v['Q'][-1])*v['pred_s']<0 for v in ordered.values()))
    assert sum(bool(v['support']) for v in ordered.values())==risk['support']==2
    assert sum(bool(v['real_conflict']) for v in ordered.values())==risk['real_conflicts']==46
    assert all(v['s']==v['pred_s'] and not v['support'] for v in cases.values())
    p,r,t=[tables[k] for k in ('pairs','registered','squares')]
    def ok(k,field='pairs'):return groups[field][k]['right'][-1]
    d6='D6:T1109-F0011-W0-V1'
    focus=['F6:T1109-'+a+'-W1-V0-B2' for a in ('F0003','F0006','F0011','F0012')]+['N6:T1109-F0004-W1-V0-B1',d6]
    tests=dict(primary=p['n']==170 and p['correct'][-1]>=162 and p['protected'],
       registered=r['n']==404 and r['correct'][-1]>=402 and r['protected'],
       interaction=t['n']==64 and t['correct'][-1]*100>=95*64 and all(not o['lost'] for o in t['delta'].values()),
       focus=all(ok(k) for k in ('6','12','37','86','94','0','22','53','110','8','74','118')) and all(ok(k,'registered') for k in focus) and all(ok(k,'squares') for k in ['F6:T1109-F0011-W1-V0','F6:T1109-F0012-W1-V0']),
       timeout=sum(ok(k) for k in ('0','18','22','102'))>=2,near=mae<=min(base),tracking=summary['tests']['tracking'],
       keep=all(ok(k) for k in ('0','8','118')) and ok(d6,'registered'),
       repair=ok('8') and ok('22') and ok('110') and ok('F6:T1109-F0012-W1-V0','squares'),support=all(bool(v['support']) for v in cases.values()))
    tests['keep_cases']=all(v['right'][-1] for v in cases.values())
    mechanism=all(ok(k) and groups['pairs'][k]['dominant'] for k in ('8','110'))
    return dict(arms=arms,groups=groups,order=ORDER,cases=sorted(cases),columns=COL),dict(tables=tables,tests=tests,
            risk=risk,near=mae,near_EFH=base,near_hypothesis=mechanism,raw_ticks=ticks_count,
            inherited_tracking=summary['arm_tracking'],candidate=all(tests.values()) and mechanism,actor_authorized=False)
from t1240_response import resource as resource_local
