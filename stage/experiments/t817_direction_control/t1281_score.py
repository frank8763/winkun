"""T1281. Joint flow corrections evaluated on the original TRAIN masks."""
from t1178_control import *
import math,numpy as np
from collections import Counter
PRE=R/'t1280a_ray_continuation'
HIST=R/'t1261_order_compatibility'
FOUR=R/'t1264_motion_return'
ORDER='PDEMFHJKLVWXBYZANUCRST'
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
COL='actual_P actual_near U_P_error C_near_error R_near_error T_P_error T_near_error T_P_clock T_near_clock T_P_active T_near_active T_minus_R_P T_minus_R_near'
MOTION='true_mm U_mm add_mm T_mm U_error_mm T_error_mm'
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
            q=np.array([r['qpos'][:7] for r in rows])
            t=np.array([[r['terms'][0],r['terms'][6]] for r in rows[1:]])
            w,i,j,z=q[:-1,3:7].T
            axis=1.-2*(j*j+z*z)+2j*(w*z+i*j)
            dx=(np.diff(q[:,0]+1j*q[:,1])*axis.conj()/abs(axis)).real*1000
        else:
            q=np.asarray([r['qpos'] for r in rows])
            t=np.asarray([r['terms'] for r in rows[1:]])[:,[0,6]]
            theta=yaw(q[:-1]);u,v=np.diff(q[:,:2],axis=0).T
            dx=1000*(np.cos(theta)*u+np.sin(theta)*v)
        assert len(t)==len(dx) and np.isfinite(dx).all()
        result[n]=(dx,t,local(q[:,:7],None,cold)[0][:,:2].copy())
    return result
def beat(z,dx,t,cold):
    L=len(t);live=np.arange(len(z))<L
    y=np.zeros((len(z),2));y[:L]=t
    m=L//100*100
    if cold:
        clk=(z[:,6]-live)[:,None]*z[:,7:9]
        on=live[:,None]*z[:,7:9]-y
        cost=np.column_stack([y,z[:,11]-y[:,0],z[:,12]-y[:,1],z[:,13]-y[:,1],
                              z[:,9:11]-y,clk,on,z[:,9]-z[:,11],z[:,10]-z[:,13]])
        rows=[[math.fsum(v) for v in r.T] for r in cost.reshape(-1,100,13)]
        motion=[]
        for j in range(0,m,100):
            true=math.fsum(dx[j:j+100]);u,h,a=[math.fsum(v) for v in z[j:j+100,:3].T]
            motion.append([true,u,a,h,u-true,h-true])
        return rows,motion
    import torch as T
    def gpu(x):return T.tensor(x,device='cuda',dtype=T.float64)
    w=gpu(z);a=gpu(y);raw=w[:,7:9];total=w[:,9:11]
    active=raw*gpu(live)[:,None]
    old=w[:,11:14];two=old[:,[0,2]]
    val=T.cat((a,old-a[:,[0,1,1]],total-a,total-active,active-a,total-two),1)
    base=gpu(dx[:m]).reshape(m//100,100).sum(1)
    u,h,add=w[:m,:3].reshape(m//100,100,3).sum(1).unbind(-1)
    return val.reshape(-1,100,13).sum(1).cpu().tolist(),T.stack([base,u,add,h,u-base,h-base],1).cpu().tolist()
def wrap(rows,motion,cold):
    def agg(x):return [math.fsum(v) for v in zip(*x)] if cold else np.sum(x,0).tolist()
    full=agg(rows)
    for r in rows+[full]:
        assert max(abs(r[5]-r[7]-r[9]),abs(r[6]-r[8]-r[10]),abs(r[5]-r[2]-r[11]),abs(r[6]-r[4]-r[12]))<1e-9
    for v in motion:
        assert max(abs(v[3]-v[1]-v[2]),abs(v[5]-v[4]-v[2]))<1e-9
    return dict(beats=rows,full=full,motion=motion,common_count=len(motion),common_sum=agg(motion) if motion else None)
def accuracy(rows,cold):
    n=len(rows)
    if not n:return dict(n=0,required=0,hits=0,U=None,T=None,passed=False)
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
    return dict(n=n,required=required,hits=hits,U=u,T=h,passed=h<u and 2*hits>required)
def split_motion(path,fc,motion,cold):
    # Valid full beats only. Position log expressed in the fork frame.
    n=len(motion)
    if not n:return []
    g=fc['goal'];v=fc['velocity'];rows=fc['radial'][:n]
    if cold:
        dest=complex(*g);vel=complex(*v)
        z=path[:,0]+1j*path[:,1]
        axis=dest-z[0];dist=abs(axis)
        rate=(vel*axis.conjugate()).real/dist if dist else 0.
        pieces=[]
        for i,(p,r) in enumerate(zip(motion,rows,strict=True),1):
            k=100*i;axis=dest-z[k];d=abs(axis)
            rate1=500*((z[k]-z[k-1])*axis.conjugate()).real/d if d else 0.
            b=.1*(rate+rate1);base=math.fsum(r[1:4])
            r0=dist-d-b
            x=1000*r[6]*(b-base);y=1000*r[6]*(r0-r[4])
            rest=-p[4]-1000*r[6]*(dist-d-r[0])
            pieces.append([float(x),float(y),float(rest)])
            dist,rate=d,rate1
    else:
        terminal=path[:100*n+1:100]
        toward=np.array(g)-terminal;d=np.linalg.norm(toward,axis=1)
        vel=np.vstack([v,(terminal[1:]-path[99:100*n:100])*500])
        rate=np.divide((vel*toward).sum(1),d,out=np.zeros_like(d),where=d>0)
        b=.1*(rate[1:]+rate[:-1]);u=np.array(rows)
        gap=(-np.diff(d)-u[:,0])*1000*u[:,6]
        x=1000*u[:,6]*(b-u[:,0]+u[:,4])
        pieces=np.stack((x,gap-x,-np.asarray(motion)[:,4]-gap),1).tolist()
    return pieces
def assure(bits,motion):
    assert len(bits)==len(motion)
    for w,m in zip(bits,motion,strict=True):
        assert abs(math.fsum(w)+m[4])<=1e-9
def motion_table(group,cold):
    results={}
    for j in (0,5,6):
        sel=[(m,z) for v in group.values() if v.get('valid',True) for i,(m,z) in enumerate(zip(v['motion'],v['pieces'],strict=True),1) if not j or i==j]
        res=accuracy([m for m,z in sel],cold)
        if sel:
            if cold:
                mag=[math.fsum(abs(z[i]) for _,z in sel)/len(sel) for i in range(3)]
                dom=[sum(abs(z[i])>math.fsum(abs(w) for k,w in enumerate(z) if k!=i) for _,z in sel) for i in range(3)]
            else:
                z=np.abs(np.array([z for _,z in sel]))
                mag=z.mean(0).tolist()
                dom=[int((z[:,i]>z[:,[(i+1)%3,(i+2)%3]].sum(1)).sum()) for i in range(3)]
            res.update(magnitude=mag,dominant=dom)
        results[str(j)]=res
    return results
def score(out,role,parallel):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    src=load(out/'REGISTRATION.json')['source'];fc=load(out/(tag+'.json'))['data']
    old=load(PRE/(role+'.json'));summary=old['summary'];old=old['data']
    base=summary['near_EFHCR']+[summary['near']]
    assert old['order']==ORDER[:-1] and set(old['arms'])==set(fc['arms'])
    arr=np.load(out/(tag+'_DELTA.npy'),mmap_mode='r')
    jobs=[(n,*src['tasks'][n]) for n in sorted(fc['arms'])]
    tab={k:v for rows in parallel(out,role,cold,jobs,True) for k,v in rows.items()}
    arms={};ticks_count=0;effective=0
    for i,(n,k,path) in enumerate(jobs):
        if i%28==0:resource(out)
        dx,t,xy=tab[n];q=fc['arms'][n];s=q['start'];sl=slice(s,s+q['length'])
        ref=old['arms'][n];r=ref['observed']
        assert r['length']==len(t) and r['steps']==len(t)+100*k
        rows,motion=beat(arr[sl],dx,t,cold)
        v=arms[n]=wrap(rows,motion,cold);w=v['full']
        v['pieces']=split_motion(xy,q,motion,cold);assure(v['pieces'],motion)
        assert len(motion)==ref['common_count']
        assert all(max(abs(x[j]-y[j]) for j in [0,1,4])<=1e-9 for x,y in zip(motion,ref['motion'],strict=True))
        assert max(abs(w[0]-r['ten'][0]),abs(w[1]-r['ten'][6]),abs(w[2]-ref['full'][2]),
                   abs(w[4]-ref['full'][4]),abs(w[3]-ref['full'][3]),abs(w[5]+w[0]-q['ten'][0]),abs(w[6]+w[1]-q['ten'][6]))<1e-9
        v.update(observed=r,ten=q['ten'],G=q['G']);ticks_count+=r['steps'];effective+=len(t)
    assert len(arms)==610 and effective<=738400
    def err(j):
        a=[abs(v['full'][j]) for v in arms.values()]
        return math.fsum(a)/len(a) if cold else float(np.mean(a))
    mae=err(6);progress=[err(2),err(5)]
    assert abs(err(4)-base[-2])<1e-9
    stats={'arms':motion_table(arms,cold)}
    groups={};tables={}
    for field,rows in old['groups'].items():
        g=groups[field]={}
        for k,o in rows.items():
            h=fc['groups'][field][k];ns=h['names']
            assert ns==o['names'] and h['valid']==o['valid']
            v=g[k]={j:o[j] for j in ('names','valid','complete','truth','coverage','lengths','observed_beats','s','pred_s','kind','real_conflict','support') if j in o}
            if not h['valid']:continue
            assert abs(o['Q'][-2]-h['R'])<1e-9
            co=[-1,1] if len(ns)==2 else [1,-1,-1,1]
            def contrast(seq):
                if cold:return [math.fsum(a*y for a,y in zip(co,col,strict=True)) for col in zip(*seq,strict=True)]
                z=np.array(seq);return (z[1]-z[0] if len(seq)==2 else (z[3]-z[2])-(z[1]-z[0])).tolist()
            real=contrast([arms[n]['observed']['ten'] for n in ns])
            b=[contrast(q) for q in zip(*(arms[n]['beats'] for n in ns),strict=True)]
            motion=[contrast(q) for q in zip(*(arms[n]['motion'] for n in ns))]
            v['pieces']=[contrast(q) for q in zip(*(arms[n]['pieces'] for n in ns))]
            assure(v['pieces'],motion)
            v.update(**wrap(b,motion,cold),Q=o['Q']+[h['T']],real=real,ten=h['ten'])
            w=v['full'];ch=h['T']-h['R']
            assert max(abs(sum(real)-v['truth']),abs(w[11]+w[12]-ch),abs(w[6]-h['ten'][6]+real[6]),
                       abs(w[5]-h['ten'][0]+real[0]),abs(w[4]-o['full'][4]))<1e-9
            if v['complete']:v['right']=o['right']+[sg(v['truth'])*sg(h['T'])>0]
        stats[field]=motion_table(g,cold)
        u=tables[field]=table(g,cold);p=summary['tables'][field]
        assert u['correct'][:-1]==p['correct'] and u['missing']==p['missing'] and u['short']==p['short']
        assert max(abs(i-j) for i,j in zip(u['mae'][:-1],p['mae']))<1e-9
    ordered={k:v for k,v in groups['registered'].items() if v['valid'] and v['s']}
    cases={k:v for k,v in ordered.items() if v['kind'] in ('loss','gain')}
    assert sorted(cases)==old['cases'] and len(cases)==13 and len(ordered)==58
    risk=summary['risk'].copy()
    risk.update(T_conflicts=sum(sg(v['Q'][-1])*v['pred_s']<0 for v in ordered.values()))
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
    tests['progress']=progress[1]<=min(summary['progress_US'])
    mechanism=all(w['passed'] for field in stats.values() for w in field.values())
    return dict(arms=arms,groups=groups,order=ORDER,cases=sorted(cases),columns=COL,motion_columns=MOTION,piece_columns='endpoint_trapezoid radial_remainder projection_rest'),dict(tables=tables,tests=tests,
            risk=risk,near=mae,near_EFHCRS=base,progress_UT=progress,motion=stats,increment_hypothesis=mechanism,raw_ticks=ticks_count,active_steps=effective,
            repair={k:v['right'][-1] for k,v in lost.items()},keep={k:v['right'][-1] for k,v in fixed.items()},
            inherited_tracking=summary['inherited_tracking'],candidate=all(tests.values()) and mechanism,actor_authorized=False)
