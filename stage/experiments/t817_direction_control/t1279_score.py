"""T1279. Conditional origin and within-beat errors evaluated on the original TRAIN masks."""
from t1178_control import *
import math,numpy as np
from collections import Counter
PRE=R/'t1278_same_pose_near'
HIST=R/'t1261_order_compatibility'
FOUR=R/'t1264_motion_return'
ORDER='PDEMFHJKLVWXBYZANUCR'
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
from t1279_carry import B,resource,forward,cold_rays,tensor_rays
from t1243_geometry import local
import gzip,itertools
COL='pred_carry pred_local E_minus_H y yaw actual_carry actual_local residual clock_C error_C error_R clock_R'
def decode(jobs,cold,out):
    assert (out/'SEAL.json').is_file()
    result={}
    for i,(n,k,path) in enumerate(jobs):
        if i%6==0:resource(out)
        off=k*100
        with gzip.open(ROOT/path/'ticks.jsonl.gz','rb') as fd:
            rows=[json.loads(line) for line in itertools.islice(fd,off-1,None)] if cold else list(map(json.loads,list(fd)[off-1:]))
        assert 1<len(rows)<=1801-off and all(r['step']==off+j for j,r in enumerate(rows))
        if cold:
            q=np.array([r['qpos'][:13] for r in rows]);t=np.asarray([r['terms'][6] for r in rows[1:]])
        else:
            q=np.array([r['qpos'] for r in rows])[:,:13].copy();t=np.asarray([r['terms'] for r in rows[1:]])[:,6].copy()
        result[n]=(local(q,None,cold)[0][:,0].copy(),t)
    return result
def beat(z,c,person,actual,t,cold,previous):
    L=len(t);ox=actual[1:];p=forward(person,L,cold);s=c[:,0]
    err=np.r_[0.,z[:L,0]-ox]
    a=err[np.arange(L)//100*100] if cold else np.repeat(err[:-1:100],100)[:L]
    f11=c[:L,2];u=z[:L];theta=u[:,2]*.5
    if cold:
        q=np.zeros((L,13));q[:,1]=u[:,1];q[:,3]=np.cos(theta);q[:,6]=np.sin(theta)
        def ray(x):
            q[:,0]=x
            return cold_rays(q,p)[:,1]
        f0,fa,fl=[ray(x) for x in (ox,ox+a,ox+err[1:]-a)]
        ac=.5*((fa-f0)+(f11-fl));al=.5*((fl-f0)+(f11-fa))
    else:
        q=np.zeros((3,L,13));q[:,:,0]=np.stack((ox,ox+a,u[:,0]-a));q[:,:,1]=u[:,1]
        q[:,:,3]=np.cos(theta);q[:,:,6]=np.sin(theta)
        f0,fa,fl=tensor_rays(q.reshape(-1,13),np.tile(p,(3,1,1)))[:,1].reshape(3,L)
        ac=(f11-f0+fa-fl)/2;al=f11-f0-ac
    active=np.arange(len(z))<L
    mat=np.zeros((len(z),12));mat[:,:2]=z[:,5:7];mat[:,2:5]=c[:,[5,7,8]]
    mat[:L,5:8]=np.stack((ac,al,f0-t),1)
    mat[:,8]=(s-active)*c[:,2];mat[:,11]=(s-active)*z[:,7]
    mat[:,9]=c[:,4];mat[:,10]=z[:,8];mat[:L,9:11]-=t[:,None]
    assert np.max(abs(mat[:,5:9].sum(1)-mat[:,9]))<1e-9
    assert np.max(abs(mat[:,10]-mat[:,9]-z[:,9]))<1e-9
    if cold:
        rows=[[math.fsum(col) for col in b.T] for b in mat.reshape(-1,100,12)]
    else:rows=mat.reshape(-1,100,12).sum(1).tolist()
    assert max(abs(math.fsum(t[j*100:(j+1)*100])-r[1]) for j,r in enumerate(previous))<1e-9
    return rows
def wrap(rows,cold,old):
    full=[math.fsum(col) for col in zip(*rows)] if cold else np.sum(rows,0).tolist()
    for r,b in zip(rows+[full],old['beats']+[old['full']],strict=True):
        assert max(abs(sum(r[:2])-b[9]),abs(sum(r[:5])-b[7]+b[6]),abs(sum(r[5:9])-r[9]),abs(r[9]-b[7]),abs(r[8]-b[4]))<1e-9
    return dict(beats=rows,full=full)
def dominant(x):
    return sg(x[0])*sg(math.fsum(x))>0 and abs(x[0])>math.fsum(map(abs,x[1:]))
def bounds(cases,cold):
    from fractions import Fraction
    cast=Fraction.from_float if cold else float
    eps=cast(1e-10);lo={};hi={};bad=[];ends={}
    for name,v in cases.items():
        direction=sg(v['truth'])
        a,b=[cast(x)*direction for x in v['Q'][-2:]]
        ends[name]=[float(a),float(b)]
        if max(a,b)<=eps:bad.append(name)
        elif a<=eps:lo[name]=float((eps-a)/(b-a))
        elif b<=eps:hi[name]=float((a-eps)/(a-b))
    x=max(lo.values(),default=0.);y=min(hi.values(),default=1.)
    return dict(endpoints=ends,impossible=sorted(bad),lower=lo,upper=hi,infimum=x,supremum=y,
        lower_keys=sorted(k for k,v in lo.items() if v==x),upper_keys=sorted(k for k,v in hi.items() if v==y),
        feasible=not bad and x<y)
def score(out,role,parallel):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    src=load(out/'REGISTRATION.json')['source'];fc=load(out/(tag+'.json'))['data']
    old=load(PRE/(role+'.json'));summary=old['summary'];old=old['data']
    prior=np.load(PRE/(tag+'_DELTA.npy'),mmap_mode='r')
    people=load(B/(tag+'.json'));people=people.get('data',people)['predictions']
    base=summary['near_EFH']+[summary['near']]
    assert old['order']==ORDER[:-1] and set(old['arms'])==set(fc['arms'])
    arr=np.load(out/(tag+'_DELTA.npy'),mmap_mode='r')
    jobs=[(n,*src['tasks'][n]) for n in sorted(fc['arms'])]
    tab={k:v for rows in parallel(out,role,cold,jobs,True) for k,v in rows.items()}
    arms={};ticks_count=0;effective=0
    for i,(n,k,path) in enumerate(jobs):
        if i%28==0:resource(out)
        ox,t=tab[n];q=fc['arms'][n];s=q['start'];sl=slice(s,s+q['length'])
        ref=old['arms'][n];r=ref['observed']
        assert r['length']==len(t) and r['steps']==len(t)+100*k
        v=arms[n]=wrap(beat(arr[sl],prior[sl],people[n]['people'],ox,t,cold,ref['beats']),cold,ref)
        assert abs(v['full'][10]-q['ten'][6]+r['ten'][6])<1e-9
        v.update(observed=r,ten=q['ten'],G=q['G']);ticks_count+=r['steps'];effective+=len(t)
    assert len(arms)==610 and effective<=738400
    mae=math.fsum(abs(v['full'][10]) for v in arms.values())/610 if cold else float(np.mean([abs(v['full'][10]) for v in arms.values()]))
    assert abs(sum(abs(v['full'][9]) for v in arms.values())/610-base[-1])<1e-9
    groups={};tables={}
    for field,rows in old['groups'].items():
        g=groups[field]={}
        for k,o in rows.items():
            h=fc['groups'][field][k];ns=h['names']
            assert ns==o['names'] and h['valid']==o['valid']
            v=g[k]={j:o[j] for j in ('names','valid','complete','truth','coverage','lengths','observed_beats','s','pred_s','kind','real_conflict','support') if j in o}
            if not h['valid']:continue
            assert abs(o['Q'][-1]-h['C'])<1e-9
            co=[-1,1] if len(ns)==2 else [1,-1,-1,1]
            def contrast(seq):
                if cold:return [math.fsum(a*y for a,y in zip(co,col,strict=True)) for col in zip(*seq,strict=True)]
                z=np.array(seq);return (z[1]-z[0] if len(seq)==2 else (z[3]-z[2])-(z[1]-z[0])).tolist()
            real=contrast([arms[n]['observed']['ten'] for n in ns])
            b=[contrast(q) for q in zip(*(arms[n]['beats'] for n in ns),strict=True)]
            v.update(**wrap(b,cold,o),Q=o['Q']+[h['R']],real=real,ten=h['ten'])
            w=v['full'];ch=h['R']-h['C'];peak=o['peak'][1]
            assert max(abs(sum(real)-v['truth']),abs(w[9]+ch-w[10]),abs(w[10]-h['ten'][6]+real[6]),abs(sum(w[:5])-o['Q'][-1]+o['Q'][-2]))<1e-9
            v['peak_C']=peak
            v['dominance']=[[dominant(u[:5]),dominant(u[5:9])] for u in ((b[peak-1] if peak else [0.]*12),w)]
            if v['complete']:v['right']=o['right']+[sg(v['truth'])*sg(h['R'])>0]
        u=tables[field]=table(g,cold);p=summary['tables'][field]
        assert u['correct'][:-1]==p['correct'] and u['missing']==p['missing'] and u['short']==p['short']
        assert max(abs(i-j) for i,j in zip(u['mae'][:-1],p['mae']))<1e-9
    ordered={k:v for k,v in groups['registered'].items() if v['valid'] and v['s']}
    cases={k:v for k,v in ordered.items() if v['kind'] in ('loss','gain')}
    assert sorted(cases)==old['cases'] and len(cases)==13 and len(ordered)==58
    risk=summary['risk'].copy()
    risk.update(R_conflicts=sum(sg(v['Q'][-1])*v['pred_s']<0 for v in ordered.values()))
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
    def changed(which):
        return {field+'/'+k:groups[field][k] for field,tbl in summary['tables'].items() for k in tbl['delta']['U'][which]}
    lost,fixed=changed('lost'),changed('fixed')
    assert len(lost)==7 and len(fixed)==8 and lost.keys().isdisjoint(fixed)
    tests['repair_seven']=all(v['right'][-1] for v in lost.values())
    tests['keep_eight']=all(v['right'][-1] for v in fixed.values())
    audit={k:dict(peak=v['peak_C'],dominance=v['dominance'],right=v['right'][-1]) for k,v in lost.items()}
    mechanism=all(v['peak_C'] in (5,6) and all(map(all,v['dominance'])) for v in lost.values())
    return dict(arms=arms,groups=groups,order=ORDER,cases=sorted(cases),columns=COL),dict(tables=tables,tests=tests,
            risk=risk,near=mae,near_EFHC=base,carry_hypothesis=mechanism,raw_ticks=ticks_count,active_steps=effective,
            seven=audit,eight={k:v['right'][-1] for k,v in fixed.items()},bounds=bounds({**lost,**fixed},cold),
            inherited_tracking=summary['inherited_tracking'],candidate=all(tests.values()) and mechanism,actor_authorized=False)
