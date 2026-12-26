"""T1287. Increment corrections evaluated on the original TRAIN masks."""
from t1178_control import *
import math,numpy as np
from collections import Counter
PRE=R/'t1286_drive_increments'
HIST=R/'t1261_order_compatibility'
FOUR=R/'t1264_motion_return'
ORDER='PDEMFHJKLVWXBYZANUCRSTOGIQ7'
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

from t1246_cross import save
COL='H_clock H_drive H_position H_yaw H_log H_error P_error N_error pred_P pred_N pred_H true_P true_N'
def decode(jobs,cold,out):
    assert (out/'SEAL.json').exists()
    tab={}
    for i,(n,k,path) in enumerate(jobs):
        if i%10==0:resource(out)
        off=k*100
        with gzip.open(ROOT/path/'ticks.jsonl.gz','rb') as fd:
            if cold:rows=[json.loads(z) for z in itertools.islice(fd,off-1,None)]
            else:rows=list(map(json.loads,list(fd)[off-1:]))
        with (ROOT/path/'decisions.jsonl').open() as stream:
            commands=[json.loads(line) for line in stream]
        L=len(rows)-1
        assert 0<L<=1800-off and all(r['step']==off+j for j,r in enumerate(rows))
        assert len(commands)==(L+off+99)//100 and all(w['k']==j for j,w in enumerate(commands))
        q=np.array([r['qpos'][:7] for r in rows])
        pose=local(q,None,cold)[0][1:]
        if cold:
            u=np.array([commands[k+j//100]['command']['a'][0] for j in range(L)],dtype='f4').astype(float)
            t=np.array([r['terms'][1:4] for r in rows[1:]])
            w,x,y,z=pose[:,3:7].T
            ang=np.angle(1-2*(y*y+z*z)+2j*(w*z+x*y))
        else:
            u=np.repeat(np.asarray([w['command']['a'] for w in commands[k:]],dtype='f4')[:,0],100)[:L]
            t=np.array([r['terms'] for r in rows[1:]])[:,1:4];ang=yaw(pose)
        tab[n]=np.column_stack([pose[:,:2],ang,u,t,np.array([[r['terms'][0],r['terms'][6]] for r in rows[1:]])])
    return tab
from t1285_score import independent,primary
def close(x):
    a=np.asarray(x)
    assert max(abs(a[:,:5].sum(1)-a[:,5]).max(),abs(a[:,8:10]-a[:,11:13]-a[:,6:8]).max())<1e-9
def commands(x,y,cold):
    a=y[::100,3];n=len(a)
    old=x[:100*n:100,13];pred=x[:100*n:100,12]
    assert old[0]==pred[0]==a[0]
    if cold:
        return [[float(t[i]) for t in (a,old,pred)]+[float(t[i]-t[i-1]) for t in (a,old,pred)] for i in range(1,n)]
    u=np.column_stack([a,old,pred]);return np.column_stack((u[1:],np.diff(u,axis=0))).tolist()
def cmd_error(arms,cold):
    samples=[row for v in arms.values() for row in v['commands']]
    assert len(samples)>0
    if cold:
        return [math.fsum(abs(x[j]-x[i]) for x in samples)/len(samples) for i,j in [(0,1),(0,2),(3,4),(3,5)]]
    import torch
    a=torch.tensor(samples,dtype=torch.float64,device='cuda').view(-1,2,3)
    return (a[:,:,1:]-a[:,:,:1]).abs().mean(0).flatten().tolist()
def score(out,role,parallel):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    src=load(out/'REGISTRATION.json')['source'];fc=load(out/(tag+'.json'))['data']
    prior=load(PRE/(role+'.json'));summary=prior['summary'];old=prior['data']
    assert old['order']==ORDER[:-1] and set(old['arms'])==set(fc['arms'])
    arr=np.load(out/(tag+'_DRIVE.npy'),mmap_mode='r')
    names=sorted(fc['arms']);jobs=[(n,*src['tasks'][n]) for n in names]
    tab={k:v for rows in parallel(out,role,cold,jobs,True) for k,v in rows.items()}
    assert len(tab)==610
    buf=np.full((len(arr),13),np.nan);arms={}
    def span(n):
        a=fc['arms'][n];return slice(a['start'],a['start']+a['length'])
    for i in range(0,len(names),32):
        resource(out);keys=names[i:i+32]
        batch=[(arr[span(n)],tab[n],fc['arms'][n]['goal']) for n in keys]
        core=[(q[:,:10],y[:,:7],g) for q,y,g in batch]
        vals=[independent(*j) for j in core] if cold else primary(core)
        for n,(q,y,goal),base0 in zip(keys,batch,vals,strict=True):
            a=fc['arms'][n];ref=old['arms'][n];truth=ref['observed']
            assert len(y)==truth['length'] and max(abs(y[:,4:7].sum(0)-truth['ten'][1:4]))<1e-9
            p=np.zeros((len(q),13));p[:,:5]=base0[:,:5];p[:,5]=base0[:,10]
            p[:,8:11]=q[:,[10,11,7]];p[:len(y),11:]=y[:,7:9];p[:,6:8]=p[:,8:10]-p[:,11:]
            close(p);buf[span(n)]=p
            beats=[[math.fsum(t) for t in b.T] for b in p.reshape(-1,100,13)] if cold else p.reshape(-1,100,13).sum(1).tolist()
            full=[math.fsum(t) for t in zip(*beats)] if cold else np.sum(beats,0).tolist()
            close(beats+[full])
            assert max(abs(full[j]-a['ten'][k]+truth['ten'][k]) for j,k in ((5,1),(6,0),(7,6)))<1e-9
            arms[n]=dict(ten=a['ten'],observed=truth,Q=a['Q'],full=full,beats=beats,length=len(y),
                         commands=commands(q,y,cold),prior_drive=[r[1] for r in ref['beats']])
    effective=sum(v['length'] for v in arms.values());ticks_count=sum(v['observed']['steps'] for v in arms.values())
    assert effective==547521 and ticks_count==907121
    def mae_of(tag0):
        z=[[abs(tag0[n]['ten'][i]-arms[n]['observed']['ten'][i]) for i in (0,6,1)] for n in names]
        return [math.fsum(f)/len(z) for f in zip(*z)] if cold else np.mean(z,0).tolist()
    term_mae=[mae_of(x) for x in [old['arms'],arms]]
    cm=cmd_error(arms,cold)
    assert max(abs(x-y) for x,y in zip(cm,summary['command_mae'],strict=True))<1e-9
    assert max(abs(a-b) for a,b in zip(term_mae[0],[summary['progress'],summary['near'],summary['term_mae_I_Q'][1][2]]))<1e-9
    prev84=load(R/'t1284_longitudinal_bridge'/(role+'.json'))['summary']
    base=prev84['near_EFHCRSTO']+[summary['near'],summary['term_mae_I_Q'][0][1]];mae=term_mae[1][1]
    groups={};tables={}
    for field,rows in old['groups'].items():
        g=groups[field]={}
        for k,o in rows.items():
            h=fc['groups'][field][k];ns=h['names']
            assert ns==o['names'] and h['valid']==o['valid']
            v=g[k]={j:o[j] for j in ('names','valid','complete','truth','coverage','lengths','observed_beats','s','pred_s','kind','real_conflict','support') if j in o}
            if not h['valid']:continue
            assert abs(o['Q'][-1]-h['I'])<1e-9
            co=[-1,1] if len(ns)==2 else [1,-1,-1,1]
            def contrast(seq):
                if cold:return [math.fsum(a*y for a,y in zip(co,col,strict=True)) for col in zip(*seq,strict=True)]
                z=np.array(seq);return (z[1]-z[0] if len(seq)==2 else (z[3]-z[2])-(z[1]-z[0])).tolist()
            real=contrast([arms[n]['observed']['ten'] for n in ns])
            b=[contrast(q) for q in zip(*(arms[n]['beats'] for n in ns),strict=True)]
            full=contrast([arms[n]['full'] for n in ns]);close(b+[full])
            changes=[h['ten'][i]-o['ten'][i] for i in (0,6,1)]
            assert abs(sum(real)-v['truth'])<1e-9 and abs(sum(changes)-h['Q']+h['I'])<1e-9
            assert max(abs(full[j]-h['ten'][a]+real[a]) for j,a in ((5,1),(6,0),(7,6)))<1e-9
            v.update(beats=b,full=full,Q=o['Q']+[h['Q']],real=real,ten=h['ten'],changes=changes,
                     prior_drive=[r[1] for r in o['beats']])
            def ray_sums(n):
                t=arr[span(n)];u=[]
                for j in [18,19]:
                    for flag in [0,1]:
                        vals=t[t[:,j+2]==flag,j]
                        u.append(math.fsum(vals) if cold else float(vals.sum()))
                return u
            rays=contrast([ray_sums(n) for n in ns])
            assert abs(sum(rays[2:])-sum(rays[:2])-changes[1])<1e-9
            v['ray']=rays
            if v['complete']:
                def good(x):return sg(v['truth'])*sg(x)>0
                v['right']=o['right']+[good(h['Q'])]
                pn=h['Q']-full[6]-full[7]
                other=math.fsum(h['ten'][i]-real[i] for i in (2,3,4,5,7,8,9))
                assert abs(pn-full[5]-other-v['truth'])<1e-9
                v.update(other=other,pn=pn,pn_ok=good(pn))
        u=tables[field]=table(g,cold);p=summary['tables'][field]
        assert u['correct'][:-1]==p['correct'] and u['missing']==p['missing'] and u['short']==p['short']
        assert max(abs(i-j) for i,j in zip(u['mae'][:-1],p['mae']))<1e-9
    ordered={k:v for k,v in groups['registered'].items() if v['valid'] and v['s']}
    cases={k:v for k,v in ordered.items() if v['kind'] in ('loss','gain')}
    assert sorted(cases)==old['cases'] and len(cases)==13 and len(ordered)==58
    risk=summary['risk'].copy()
    risk.update(V_conflicts=sum(sg(v['Q'][-1])*v['pred_s']<0 for v in ordered.values()))
    assert sum(bool(v['support']) for v in ordered.values())==risk['support']==2
    assert sum(bool(v['real_conflict']) for v in ordered.values())==risk['real_conflicts']==46
    assert all(v['s']==v['pred_s'] and not v['support'] for v in cases.values())
    p,r,t=[tables[k] for k in ('pairs','registered','squares')]
    def ok(k,field='pairs'):return groups[field][k]['right'][-1]
    d6='D6:T1109-F0011-W0-V1'
    focus=['F6:T1109-'+a+'-W1-V0-B2' for a in ('F0003','F0006','F0011','F0012')]+['N6:T1109-F0004-W1-V0-B1',d6]
    tests=dict(primary=p['n']==170 and p['correct'][-1]>=162 and p['protected'],
       registered=r['n']==404 and r['correct'][-1]>=402 and r['protected'],
       interaction=t['n']==64 and t['protected'] and t['correct'][-1]*100>=95*64 and all(not o['lost'] for o in t['delta'].values()),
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
    tests['progress']=term_mae[1][0]<=min(prev84['progress_USTOG'])
    tests['terms']=all(v<=u for u,v in zip(*term_mae)) and all(x<=y for x,y in zip(term_mae[1],summary['term_mae_I_Q'][0])) and term_mae[1][2]<=0.12064014976483603
    tests['motion']=summary['tests']['motion']
    tests['risk_direction']=risk['real_conflicts']==0 and risk['V_conflicts']==0
    tests['drive']=cm[1]<=cm[0] and cm[3]<=cm[2]
    checks=mapped(summary['focus']);tests['extra']=all(v['right'][-1] for v in checks.values())
    windows={}
    for k,lo,hi in [('registered/D6:T1109-F0011-W0-V0',5,6),('squares/N6:T1109-F0006-W1-V0',8,12)]:
        v=checks[k];ix=slice(lo-1,hi)
        old0=v['prior_drive'];new0=[r[1] for r in v['beats']]
        assert len(new0)==len(old0)==12
        before,after=[math.fsum(a[ix]) if cold else float(np.sum(a[ix])) for a in (old0,new0)]
        windows[k]=dict(lo=lo,hi=hi,before=before,after=after,total_before=math.fsum(old0),total_after=math.fsum(new0),
            before_series=old0,after_series=new0,truth=v['truth'],I85=v['Q'][-3],Q86=v['Q'][-2],V87=v['Q'][-1],pn=v['pn'],
            passed=abs(after)<min(abs(before),abs(summary['windows'][k]['before'])) and v['right'][-1])
    tests['windows']=all(w['passed'] for w in windows.values())
    tests['previous_one']=all(w['right'][-1] for k,w in lost.items() if summary['repair'][k])
    tests['remaining_six']=all(w['right'][-1] for k,w in lost.items() if not summary['repair'][k])
    assert sum(summary['repair'].values())==1
    from t1287_attribution import attribute
    att=attribute(out,src,fc,cold)
    def changed(which):
        return [f+'/'+k for f,x in summary['tables'].items() for k in x['delta']['I'][which]]
    six=mapped(changed('lost'));one=mapped(changed('fixed'));assert len(six)==6 and len(one)==1
    tests['recover6']=all(v['right'][-1] for v in six.values())
    tests['keep1']=all(v['right'][-1] for v in one.values())
    tests['near_both']=mae<min(a[1] for a in summary['term_mae_I_Q'])
    return dict(data=dict(arms=arms,groups=groups,order=ORDER,cases=sorted(cases),columns=COL,
          command_columns='actual old new actual_diff old_diff new_diff, from beat 2, observed decisions only'),
         arrays=save(out,role+'_PARTS',buf),summary=dict(tables=tables,tests=tests,windows=windows,term_mae_Q_V=term_mae,
         attribution=att,absolute_m=fc['absolute_m'],six={k:v['right'][-1] for k,v in six.items()},
         one={k:v['right'][-1] for k,v in one.items()},I85terms=summary['term_mae_I_Q'][0],
         mechanism=tests['recover6'] and tests['keep1'] and tests['near_both'],
         command_mae=cm,commands=sum(len(v['commands']) for v in arms.values()),changed=fc['changed_drives'],
         risk=risk,near=mae,progress=term_mae[1][0],raw_ticks=ticks_count,active_steps=effective,
         repair={k:v['right'][-1] for k,v in lost.items()},keep={k:v['right'][-1] for k,v in fixed.items()},
         previous=summary['repair'],focus={k:v['right'][-1] for k,v in checks.items()},
         inherited_tracking=summary['inherited_tracking'],candidate=all(tests.values()),actor_authorized=False))
