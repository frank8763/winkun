"""T1285. Common-clock corrections evaluated on the original TRAIN masks."""
from t1178_control import *
import math,numpy as np
from collections import Counter
PRE=R/'t1284_longitudinal_bridge'
HIST=R/'t1261_order_compatibility'
FOUR=R/'t1264_motion_return'
ORDER='PDEMFHJKLVWXBYZANUCRSTOGI'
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
COL='H_clock H_drive H_position H_yaw H_log D_clock D_position D_log S_clock S_log H_error D_error S_error'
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
        tab[n]=np.column_stack([pose[:,:2],ang,u,t])
    return tab
def independent(q,y,goal):
    L=len(y);z=q[:L];u=y[:,3];p=np.zeros((len(q),13))
    g=complex(*goal)-y[:,0]-1j*y[:,1];h=z[:,0]+1j*z[:,1]
    def c(v,angle):return np.maximum(0.,np.cos(np.angle(v)-angle))
    a=c(g,y[:,2]);b=c(h,y[:,2]);e=c(g,z[:,2]);f=z[:,5]
    w=((1.+u)*.5)**2;v=z[:,4];j=.0075*(v+w)
    p[:,[0,5,8]]=q[:,7:]
    p[:L,0]-=.03*v*f;p[:L,5]+=.005*z[:,6];p[:L,8]+=.005
    p[:L,1]=.015*(v-w)*(a+f)
    p[:L,2]=j*((b-a)+(f-e));p[:L,3]=j*((e-a)+(f-b))
    p[:L,4]=.03*w*a-y[:,4]
    p[:L,6]=-.005*(z[:,6]-abs(g));p[:L,7]=-.005*abs(g)-y[:,5]
    p[:L,9]=-.005-y[:,6]
    p[:,10:]=q[:,7:];p[:L,10:]-=y[:,4:]
    return p
def primary(batch):
    import torch as t
    size=[len(q) for q,y,g in batch]
    def gpu(x):return t.as_tensor(x,device='cuda',dtype=t.float64)
    q=gpu(np.concatenate([z for z,y,g in batch]))
    ids=np.concatenate([np.arange(len(y))+i for (z,y,g),i in zip(batch,np.cumsum([0]+size[:-1]))])
    ii=t.as_tensor(ids,device='cuda');r=q[ii];y=gpu(np.concatenate([y for z,y,g in batch]))
    g=gpu(np.concatenate([np.broadcast_to(g,(len(y),2)) for z,y,g in batch]))-y[:,:2]
    def cos(vec,angle):
        return ((vec[:,0]*angle.cos()+vec[:,1]*angle.sin())/vec.norm(dim=1).clamp_min(1e-15)).relu()
    c0=cos(g,y[:,2]);c1=cos(r[:,:2],r[:,2])
    swap=cos(g,r[:,2])-cos(r[:,:2],y[:,2])
    v0=(y[:,3]+1).square()/4;v1=r[:,4]
    p=q.new_zeros((len(q),13))
    mask=q.new_zeros(len(q));mask[ii]=1
    p[:,0]=(q[:,3]-mask)*q[:,4]*q[:,5]*.03
    p[:,5]=-.005*(q[:,3]-mask)*q[:,6];p[:,8]=-.005*(q[:,3]-mask)
    p[ii,1]=.015*(c0+c1)*(v1-v0)
    p[ii,2]=.0075*(v1+v0)*(c1-c0-swap);p[ii,3]=.0075*(v1+v0)*(c1-c0+swap)
    p[ii,4]=.03*v0*c0-y[:,4]
    d=g.norm(dim=1);p[ii,6]=.005*(d-r[:,6]);p[ii,7]=-.005*d-y[:,5];p[ii,9]=-.005-y[:,6]
    p[:,10:]=q[:,7:];p[ii,10:]-=y[:,4:]
    return np.split(p.cpu().numpy(),np.cumsum(size)[:-1])
def close(x):
    a=np.asarray(x)
    assert max(abs(a[:,:5].sum(1)-a[:,10]).max(),abs(a[:,5:8].sum(1)-a[:,11]).max(),abs(a[:,8:10].sum(1)-a[:,12]).max())<1e-9
def score(out,role,parallel):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    src=load(out/'REGISTRATION.json')['source'];fc=load(((R/"t1285_common_clock") if cold else out)/(tag+'.json'))['data']
    prior=load(PRE/(role+'.json'));summary=prior['summary'];old=prior['data']
    assert old['order']==ORDER[:-1] and set(old['arms'])==set(fc['arms'])
    arr=np.load(((R/"t1285_common_clock") if cold else out)/(tag+'_CLOCK.npy'),mmap_mode='r')
    names=sorted(fc['arms']);jobs=[(n,*src['tasks'][n]) for n in names]
    tab={k:v for rows in parallel(out,role,cold,jobs,True) for k,v in rows.items()}
    assert len(tab)==610
    buf=np.full((len(arr),13),np.nan);arms={}
    def span(n):
        a=fc['arms'][n];return slice(a['start'],a['start']+a['length'])
    for i in range(0,len(names),32):
        resource(out);keys=names[i:i+32]
        batch=[(arr[span(n)],tab[n],fc['arms'][n]['goal']) for n in keys]
        vals=[independent(*j) for j in batch] if cold else primary(batch)
        for n,(q,y,goal),p in zip(keys,batch,vals,strict=True):
            a=fc['arms'][n];ref=old['arms'][n];truth=ref['observed']
            assert len(y)==truth['length'] and max(abs(y[:,4:].sum(0)-truth['ten'][1:4]))<1e-9
            close(p);buf[span(n)]=p
            beats=[[math.fsum(t) for t in b.T] for b in p.reshape(-1,100,13)] if cold else p.reshape(-1,100,13).sum(1).tolist()
            full=[math.fsum(t) for t in zip(*beats)] if cold else np.sum(beats,0).tolist()
            close(beats+[full])
            bridge=[ref['ten'][j]-a['ten'][j] for j in (1,2,3)]
            assert max(abs(full[9+j]-a['ten'][j]+truth['ten'][j]) for j in (1,2,3))<1e-9
            arms[n]=dict(ten=a['ten'],observed=truth,I=a['I'],full=full,beats=beats,length=len(y),
                    survival=math.fsum(q[:,3]),G_minus_I=bridge)
    effective=sum(v['length'] for v in arms.values());ticks_count=sum(v['observed']['steps'] for v in arms.values())
    assert effective==547521 and ticks_count==907121
    def mae_of(tag0):
        z=[abs(np.array(tag0[n]['ten'][1:4])-arms[n]['observed']['ten'][1:4]) for n in names]
        return [math.fsum(f)/len(z) for f in zip(*z)] if cold else np.mean(z,0).tolist()
    term_mae=[mae_of(x) for x in [old['arms'],arms]]
    base=summary['near_EFHCRSTO'];mae=summary['near']
    groups={};tables={}
    for field,rows in old['groups'].items():
        g=groups[field]={}
        for k,o in rows.items():
            h=fc['groups'][field][k];ns=h['names']
            assert ns==o['names'] and h['valid']==o['valid']
            v=g[k]={j:o[j] for j in ('names','valid','complete','truth','coverage','lengths','observed_beats','s','pred_s','kind','real_conflict','support') if j in o}
            if not h['valid']:continue
            assert abs(o['Q'][-1]-h['G'])<1e-9
            co=[-1,1] if len(ns)==2 else [1,-1,-1,1]
            def contrast(seq):
                if cold:return [math.fsum(a*y for a,y in zip(co,col,strict=True)) for col in zip(*seq,strict=True)]
                z=np.array(seq);return (z[1]-z[0] if len(seq)==2 else (z[3]-z[2])-(z[1]-z[0])).tolist()
            real=contrast([arms[n]['observed']['ten'] for n in ns])
            b=[contrast(q) for q in zip(*(arms[n]['beats'] for n in ns),strict=True)]
            full=contrast([arms[n]['full'] for n in ns]);close(b+[full])
            bridge=contrast([arms[n]['G_minus_I'] for n in ns])
            assert abs(sum(real)-v['truth'])<1e-9 and abs(sum(bridge)-h['G']+h['I'])<1e-9
            assert max(abs(full[9+j]-h['ten'][j]+real[j]) for j in (1,2,3))<1e-9
            v.update(beats=b,full=full,Q=o['Q']+[h['I']],real=real,ten=h['ten'],G_minus_I=bridge)
            if v['complete']:
                def good(x):return sg(v['truth'])*sg(x)>0
                v['right']=o['right']+[good(h['I'])]
                parts=dict(clock=full[0]+full[5]+full[8],drive=full[1],position=full[2],yaw=full[3],distance=full[6],
                           residual=full[4]+full[7]+full[9],other=sum(h['ten'][j]-real[j] for j in (4,5,7,8,9)))
                pn=h['I']-sum(h['ten'][j]-real[j] for j in (0,6))
                assert abs(pn-sum(parts.values())-v['truth'])<1e-9
                v.update(parts=parts,pn=pn,pn_ok=good(pn),less_clock=pn-parts['clock'],clock_ok=good(pn-parts['clock']))
        u=tables[field]=table(g,cold);p=summary['tables'][field]
        assert u['correct'][:-1]==p['correct'] and u['missing']==p['missing'] and u['short']==p['short']
        assert max(abs(i-j) for i,j in zip(u['mae'][:-1],p['mae']))<1e-9
    ordered={k:v for k,v in groups['registered'].items() if v['valid'] and v['s']}
    cases={k:v for k,v in ordered.items() if v['kind'] in ('loss','gain')}
    assert sorted(cases)==old['cases'] and len(cases)==13 and len(ordered)==58
    risk=summary['risk'].copy()
    risk.update(I_conflicts=sum(sg(v['Q'][-1])*v['pred_s']<0 for v in ordered.values()))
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
    tests['progress']=summary['tests']['progress']
    tests['terms']=all(v<=u for u,v in zip(*term_mae))
    tests['motion']=summary['increment_hypothesis']
    tests['risk_direction']=risk['real_conflicts']==0 and risk['I_conflicts']==0
    guards=list(summary['diagnosis']['protection'])+['pairs/94','pairs/118','squares/N6:T1109-F0006-W1-V0']
    checks=mapped(guards);tests['extra']=all(v['right'][-1] for v in checks.values())
    targets=mapped(['registered/D6:T1109-F0011-W0-V0','squares/N6:T1109-F0006-W1-V0'])
    watch={**lost,**fixed}
    broken=sorted(k for k,v in watch.items() if v['pn_ok'] and not v['clock_ok'])
    clock_gate=all(v['clock_ok'] for v in targets.values()) and not broken
    def sub(v):
        return dict(truth=v['truth'],G=v['Q'][-2],I=v['Q'][-1],pn=v['pn'],less_clock=v['less_clock'],
              pn_ok=v['pn_ok'],clock_ok=v['clock_ok'],parts=v['parts'],full=v['full'],G_minus_I=v['G_minus_I'])
    return dict(data=dict(arms=arms,groups=groups,order=ORDER,cases=sorted(cases),columns=COL),
         arrays=save(out,role+'_PARTS',buf),summary=dict(tables=tables,tests=tests,clock_hypothesis=clock_gate,
         clock_lost=broken,focus={k:sub(v) for k,v in checks.items()},term_mae_G_I=term_mae,
         risk=risk,near=mae,progress=summary['progress_USTOG'][-1],raw_ticks=ticks_count,active_steps=effective,
         repair={k:v['right'][-1] for k,v in lost.items()},keep={k:v['right'][-1] for k,v in fixed.items()},
         inherited_tracking=summary['inherited_tracking'],candidate=all(tests.values()),actor_authorized=False))
