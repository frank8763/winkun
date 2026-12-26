"""T1284. Joint flow corrections evaluated on the original TRAIN masks."""
from t1178_control import *
import math,numpy as np
from collections import Counter
PRE=R/'t1282_shared_boundary'
HIST=R/'t1261_order_compatibility'
FOUR=R/'t1264_motion_return'
ORDER='PDEMFHJKLVWXBYZANUCRSTOG'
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
from t1240_response import resource
from t1243_geometry import yaw,local
import gzip,itertools

from t1283_rays import frozen,scene,scan_cold,scan_main,save
from concurrent.futures import ThreadPoolExecutor
import queue
Z=R/'t1283_ray_attribution'
COL='P_start P_inside P_other P_clock N_start N_inside N_other N_clock G_errorP G_errorN G_minus_O_P G_minus_O_N O_x_error_m'
def decode(jobs,cold,out):
    assert not cold and (out/'SEAL.json').exists()
    tab={}
    for i,(n,k,path) in enumerate(jobs):
        if i%10==0:resource(out)
        off=k*100
        with gzip.open(ROOT/path/'ticks.jsonl.gz','rb') as fd:
            rows=list(map(json.loads,list(fd)[off-1:]))
        assert 1<len(rows)<=1801-off and all(r['step']==off+j for j,r in enumerate(rows))
        q=np.array([r['qpos'][:7] for r in rows])
        p=local(q,None,False)[0]
        t=np.array([r['terms'] for r in rows[1:]])[:,[0,6]]
        tab[n]=np.column_stack([p[1:,0],t])
    return tab
def cold_effect(z,goal,y):
    L=len(y);z=z[:L];ox=np.r_[0.,z[:,0]];ax=np.r_[0.,y[:,0]]
    e=ox-ax;b=np.arange(L)//100*100;carry=e[b]
    yy=np.r_[0.,z[:,1]];g=complex(*goal)
    def calc(before,after):
        p=80*(abs(g-before-1j*yy[:-1])-abs(g-after-1j*yy[1:])).clip(-.02,.02)
        q=z.copy();q[:,0]=after
        return np.column_stack([p,scan_cold(q)[:,6]])
    base=calc(ax[:-1],ax[1:]);a=calc(ax[:-1]+carry,ax[1:]+carry);l=calc(ox[:-1]-carry,ox[1:]-carry)
    return np.stack([base,a,l],1)
def main_effect(batch):
    import torch as t
    # Split into variable-length valid sequences before concatenating, never mixing endpoints.
    rows=[];sizes=[]
    for z,goal,y in batch:
        L=len(y);sizes.append(L);v=z[:L]
        prev=np.vstack([np.zeros((1,2)),v[:-1,:2]])
        truth=np.r_[0.,y[:,0]]
        off=np.r_[0.,v[:,0]]-truth
        a=np.repeat(off[:-1:100],100)[:L]
        rows.append(np.column_stack([v,prev,truth[:-1],truth[1:],a,np.broadcast_to(goal,(L,2))]))
    x=t.as_tensor(np.concatenate(rows),dtype=t.float64,device='cuda')
    i=x[:,9:11];a=x[:,11:12];g=x[:,12:]
    u=t.stack([i,i+a,x[:,[7,0]]-a],1)
    dy=g[:,1:2]-x[:,[8,1]]
    dist=t.sqrt((g[:,None,0:1]-u).square()+dy[:,None,:].square())
    p=80*(dist[:,:,0]-dist[:,:,1]).clamp(-.02,.02)
    q=x[:,None,:7].expand(-1,3,-1).clone();q[:,:,0]=u[:,:,1]
    n=scan_main(q.reshape(-1,7))[:,6].reshape(-1,3)
    return np.split(np.stack([p.cpu().numpy(),n],2),np.cumsum(sizes)[:-1])
def make(v,y,h,o,ref,cold):
    L=len(y);N=len(h);p=np.zeros((N,13))
    real=np.zeros((N,2));real[:L]=y[:,1:]
    base,a,l=v.transpose(1,0,2);top=o[:L,7:9]
    if cold:
        A=.5*((a-base)+(top-l));B=.5*((l-base)+(top-a))
    else:
        A=((top-base)+(a-l))/2;B=top-base-A
    p[:L,[0,4]]=A;p[:L,[1,5]]=B;p[:L,[2,6]]=base-real[:L]
    p[:,[3,7]]=o[:,9:11];p[:L,[3,7]]-=top
    p[:,8:10]=h[:,5:7]-real;p[:,10:12]=h[:,5:7]-o[:,9:11];p[:L,12]=o[:L,3]-y[:,0]
    assert abs(p[:,:8].reshape(N,2,4).sum(2)-o[:,9:11]+real).max()<=1e-9
    assert np.max(abs(p[:,8:10]-p[:,10:12]-o[:,9:11]+real))<=1e-9
    beats=[[math.fsum(t) for t in a.T] for a in p.reshape(-1,100,13)] if cold else p.reshape(-1,100,13).sum(1).tolist()
    # Column 12 is a sample value, not an additive quantity. Report last valid x error for each beat.
    for i,row in enumerate(beats):row[12]=float(p[min(L,(i+1)*100)-1,12]) if i*100<L else 0.
    full=[math.fsum(t) for t in zip(*beats)] if cold else np.sum(beats,0).tolist()
    full[12]=float(p[L-1,12])
    closure(beats,full,ref)
    m=L//100;motion=[]
    assert m==len(ref['motion'])
    for row,axis in zip(ref['motion'],h[:m*100,7].reshape(m,100),strict=True):
        dist=math.fsum(axis) if cold else float(axis.sum())
        motion.append([row[0],row[1],dist-row[1],dist,row[4],dist-row[0]])
    return p,dict(length=L,beats=beats,full=full,motion=motion)
def closure(beats,full,ref):
    for a,b in zip(beats+[full],ref['beats']+[ref['full']],strict=True):
        assert max(abs(sum(a[:4])-b[5]),abs(sum(a[4:8])-b[6]),abs(a[8]-a[10]-b[5]),abs(a[9]-a[11]-b[6]))<=1e-9
def motion_table(group,cold):
    return {str(j):accuracy([m for v in group.values() if v.get('valid',True) for i,m in enumerate(v['motion'],1) if not j or i==j],cold) for j in (0,5,6)}
def accuracy(rows,cold):
    n=len(rows)
    if not n:return dict(n=0,required=0,hits=0,U=None,G=None,passed=False)
    if cold:
        required=sum(sg(r[4])!=0 for r in rows)
        hits=sum(sg(r[4])*sg(r[2])<0 for r in rows)
        u,h=[math.fsum(abs(v[j]) for v in rows)/n for j in (4,5)]
    else:
        import torch as T
        x=T.tensor(rows,device='cuda',dtype=T.float64)
        u,h=x[:,4:].abs().mean(0).tolist()
        req=-x[:,4];add=x[:,2];required=int((req.abs()>1e-10).sum().item())
        hits=int((((req>1e-10)&(add>1e-10))|((req< -1e-10)&(add< -1e-10))).sum().item())
    return dict(n=n,required=required,hits=hits,U=u,G=h,passed=h<u and 2*hits>required)

FACT=['progress_x','near_x','carry','inside','joint','both']
def interval(rows,cold):
    a=0.;b=1.;left=right=None;impossible=[]
    for k,v in sorted(rows.items()):
        s=sg(v['truth']);q=v['Q'][-2];d=v['effects']['joint']
        if not s or (sg(q)!=s and sg(q-d)!=s):impossible.append(k);continue
        if d:
            r=(s*q-1e-10)/(s*d) if cold else (q-s*1e-10)/d
            if s*d>0 and r<=b:b=float(r);right=k
            if s*d<0 and r>=a:a=float(r);left=k
    return dict(infimum=a,supremum=b,lower_witness=left,upper_witness=right,impossible=impossible,feasible=not impossible and a<b)
def diagnose(groups,tables,prior,cold):
    rows={f+'/'+k:v for f,r in groups.items() for k,v in r.items() if v.get('complete')}
    both={k:rows[k] for k in list(prior['keep'])+list(prior['repair'])}
    guards=['pairs/0','pairs/22','registered/D6:T1109-F0011-W0-V0','registered/D6:T1109-F0011-W0-V1','squares/F6:T1109-F0011-W1-V0','squares/F6:T1109-F0012-W1-V0']
    audit={k:dict(O=rows[k]['right'][-2],G=rows[k]['right'][-1],joint=rows[k]['deduct']['joint']) for k in guards}
    full={k:v for k,v in rows.items() if v['right'][-2] or k in both}
    effects={}
    for name in FACT:
        col=effects[name]={}
        for field,r in groups.items():
            good={k for k,v in r.items() if v.get('complete') and v['right'][-2]}
            ok={k for k,v in r.items() if v.get('complete') and v['deduct'][name]}
            col[field]=dict(correct=len(ok),fixed=sorted(ok-good),lost=sorted(good-ok))
        for c in ('keep','repair'):col[c]=sum(both[k]['deduct'][name] for k in prior[c])
    gate=all(v['deduct']['joint'] for v in full.values()) and all(v['joint'] for v in audit.values())
    return dict(effects=effects,protection=audit,watch_interval=interval(both,cold),protected_interval=interval(full,cold),hypothesis=gate)
def score(out,role,parallel):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    src=load(out/'REGISTRATION.json')['source'];fc=load(out/(tag+'.json'))['data']
    prior=load(PRE/(role+'.json'));summary=prior['summary'];old=prior['data']
    base=summary['near_EFHCRST']+[summary['near']];prevP=summary['progress_USTO']
    assert old['order']==ORDER[:-1] and set(old['arms'])==set(fc['arms'])
    arr=np.load(out/(tag+'_BRIDGE.npy'),mmap_mode='r');_,refs,people,raw=frozen(tag)
    names=sorted(fc['arms']);jobs=[(n,*src['tasks'][n]) for n in names]
    if cold:
        dx=np.load(Z/'INDEPENDENT_PARTS.npy',mmap_mode='r')
        truth=np.load(PRE/'BOUNDARY_ACTIVE.npy',mmap_mode='r')
        index=load(PRE/'BOUNDARY.json')['data']['arms']
    else:tab={k:v for rows in parallel(out,role,cold,jobs,True) for k,v in rows.items()}
    buf=np.empty((len(arr),13));arms={}
    def prep(n):
        q=refs[n];s=q['start'];sl=slice(s,s+q['length']);z=scene(n,cold,refs,people,raw)
        if cold:
            i=index[n]['start'];L=index[n]['count'];y=np.column_stack([raw[s:s+L,3]-dx[s:s+L,25],truth[i:i+L,1:]])
        else:y=tab[n]
        assert len(y)==old['arms'][n]['observed']['length']
        return z,q['goal'],y
    def end(n,y,v):
        q=fc['arms'][n];s=q['start'];sl=slice(s,s+q['length'])
        ref=old['arms'][n];mat,w=make(v,y,arr[sl],raw[sl],ref,cold)
        buf[sl]=mat
        assert max(abs(w['full'][j]-q['ten'][k]+ref['observed']['ten'][k]) for j,k in [(8,0),(9,6)])<1e-9
        w.update(ten=q['ten'],observed=ref['observed'],G=q['G'])
        return w
    cores=queue.SimpleQueue()
    for i in [8,9,10,11,12,13,15,24,25,26,27,28,29,31]:cores.put(i)
    def bind():os.sched_setaffinity(0,{cores.get()})
    with ThreadPoolExecutor(14,initializer=bind) as pool:
        for i in range(0,len(names),14):
            resource(out);keys=names[i:i+14]
            values=list(pool.map(prep,keys));ys=[v[2] for v in values]
            result=list(pool.map(cold_effect,*zip(*values))) if cold else main_effect(values)
            arms.update(zip(keys,pool.map(end,keys,ys,result),strict=True))
    effective=sum(v['length'] for v in arms.values());ticks_count=sum(v['observed']['steps'] for v in arms.values())
    assert effective==547521 and ticks_count==907121
    def err(j):
        vals=[abs(v['full'][j]) for v in arms.values()]
        return math.fsum(vals)/len(vals) if cold else float(np.mean(vals))
    mae=err(9);progress=[prevP[0],err(8)]
    stats={'arms':motion_table(arms,cold)}
    groups={};tables={}
    for field,rows in old['groups'].items():
        g=groups[field]={}
        for k,o in rows.items():
            h=fc['groups'][field][k];ns=h['names']
            assert ns==o['names'] and h['valid']==o['valid']
            v=g[k]={j:o[j] for j in ('names','valid','complete','truth','coverage','lengths','observed_beats','s','pred_s','kind','real_conflict','support') if j in o}
            if not h['valid']:continue
            assert abs(o['Q'][-1]-h['O'])<1e-9
            co=[-1,1] if len(ns)==2 else [1,-1,-1,1]
            def contrast(seq):
                if cold:return [math.fsum(a*y for a,y in zip(co,col,strict=True)) for col in zip(*seq,strict=True)]
                z=np.array(seq);return (z[1]-z[0] if len(seq)==2 else (z[3]-z[2])-(z[1]-z[0])).tolist()
            real=contrast([arms[n]['observed']['ten'] for n in ns])
            b=[contrast(q) for q in zip(*(arms[n]['beats'] for n in ns),strict=True)]
            motion=[contrast(q) for q in zip(*(arms[n]['motion'] for n in ns))]
            full=contrast([arms[n]['full'] for n in ns]);closure(b,full,o)
            v.update(beats=b,full=full,motion=motion,Q=o['Q']+[h['G']],real=real,ten=h['ten'])
            assert max(abs(sum(real)-v['truth']),abs(full[10]+full[11]-h['G']+h['O']),abs(full[8]-h['ten'][0]+real[0]),abs(full[9]-h['ten'][6]+real[6]))<1e-9
            if v['complete']:
                v['right']=o['right']+[sg(v['truth'])*sg(h['G'])>0]
                px=full[0]+full[1];nx=full[4]+full[5]
                effects=[px,nx,full[0]+full[4],full[1]+full[5],px+nx,math.fsum(full[:8])]
                v['effects']=dict(zip(FACT,effects))
                v['deduct']={key:sg(v['truth'])*sg(h['O']-e)>0 for key,e in v['effects'].items()}
        stats[field]=motion_table(g,cold)
        u=tables[field]=table(g,cold);p=summary['tables'][field]
        assert u['correct'][:-1]==p['correct'] and u['missing']==p['missing'] and u['short']==p['short']
        assert max(abs(i-j) for i,j in zip(u['mae'][:-1],p['mae']))<1e-9
    ordered={k:v for k,v in groups['registered'].items() if v['valid'] and v['s']}
    cases={k:v for k,v in ordered.items() if v['kind'] in ('loss','gain')}
    assert sorted(cases)==old['cases'] and len(cases)==13 and len(ordered)==58
    risk=summary['risk'].copy()
    risk.update(G_conflicts=sum(sg(v['Q'][-1])*v['pred_s']<0 for v in ordered.values()))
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
    def mapped(keys):
        return {k:groups[k.split('/')[0]][k.split('/')[1]] for k in keys}
    lost,fixed=mapped(summary['repair']),mapped(summary['keep'])
    assert len(lost)==7 and len(fixed)==7 and lost.keys().isdisjoint(fixed)
    tests['repair_seven']=all(v['right'][-1] for v in lost.values())
    tests['keep_seven']=all(v['right'][-1] for v in fixed.values())
    tests['progress']=progress[1]<=min(prevP)
    mechanism=all(w['passed'] for field in stats.values() for w in field.values())
    checks=diagnose(groups,tables,summary,cold)
    tests['extra']=all(v['G'] for v in checks['protection'].values())
    return dict(data=dict(arms=arms,groups=groups,order=ORDER,cases=sorted(cases),columns=COL,motion_columns='true_mm U_mm add_mm G_mm U_error_mm G_error_mm'),
          arrays=save(out,role+'_PARTS',buf),summary=dict(tables=tables,tests=tests,diagnosis=checks,
            risk=risk,near=mae,near_EFHCRSTO=base,progress_USTOG=prevP+[progress[1]],motion=stats,increment_hypothesis=mechanism,raw_ticks=ticks_count,active_steps=effective,
            repair={k:v['right'][-1] for k,v in lost.items()},keep={k:v['right'][-1] for k,v in fixed.items()},
            inherited_tracking=summary['inherited_tracking'],candidate=all(tests.values()) and mechanism,actor_authorized=False))
