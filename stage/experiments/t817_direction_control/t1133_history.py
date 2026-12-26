"""Frozen input audit. History classes and two sensor contrasts. No policy construction."""
import contextlib,fcntl,json,math,sys,subprocess,time,traceback
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import t1091_r1_exporter as x
R=x.RUNS;E=x.HERE;D=x.DOC
H=R/'t1130_turn';T=R/'t1131_clearance';B=R/'t1132_pose_error_recovery'
O=R/'t1133_history';REG=O/'REGISTRATION.json'
BASE=dict(physics=0,policy_queries=0,actor_gate='NO-GO',**x.BASE)
def rel(p):return str(p.relative_to(x.ROOT))
def retired(z):
    p=Path('/proc',str(z['pid']),'stat')
    assert not p.exists() or int(p.read_text().rsplit(')',1)[1].split()[19])!=int(z['ticks'])
def check(g):
    g.check()
    assert not (O/'STOP').exists() and not any(O.glob('*FAIL*'))
def register(g):
    assert not list(R.glob('t1133*')) and not list(D.glob('T1133_FAIL*'))
    assert x.sha(B/'RECEIPT.sha256')=='88a2c6484961760327effcaf9a4aad31fc3b09bd8aa6f183f0814ad99f9a25f8'
    prior={};files=set()
    for s in (B,T,H):
        subprocess.run(['sha256sum','--check','--quiet',str(s/'RECEIPT.sha256')],cwd=x.ROOT,check=True)
        a=x.read(s/'LOCAL_READBACK.json');retired(a)
        for i,v in a['retired']:retired(dict(pid=i,ticks=v))
        files.update(s/n for n in ['LOCAL_READBACK.json','SHA256.txt','RECEIPT.sha256'])
        for line in (s/'SHA256.txt').read_text().splitlines():
            h,k=line.split('  ',1)
            if k.endswith('/decisions.jsonl'):assert prior.setdefault(k,h)==h
            else:prior.setdefault(k,h)
    assert x.read(B/'LOCAL_READBACK.json')['read_span_deviation'] and x.read(B/'INDEPENDENT.json')['pose_gate']=='FAIL'
    assert x.read(B/'CONTRAST_INDEPENDENT.json')['status']=='PASS_ARITHMETIC'
    assert x.read(T/'INDEPENDENT.json')['status']=='PASS_RECONSTRUCTION'
    assert x.read(H/'analysis/INDEPENDENT.json')['status']=='PASS_CONTINUED_AGGREGATION'
    paths=x.read(T/'WHEEL_PLAN.json')['paths']
    assert len(paths)==192 and set(paths.values())=={k for k in prior if k.endswith('/decisions.jsonl')}
    assert paths==x.read(B/'REGISTRATION.json')['decisions']
    for folder in (B,T,H):
        table={line[66:]:line[:64] for line in (folder/'SHA256.txt').read_text().splitlines()}
        assert all(table[v]==prior[v] for v in paths.values())
    assert x.read(H/'REGISTRATION.json')['actor_sha']=='851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9'
    for i in range(8,16):assert Path(f'/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list').read_text().strip()==f'{i},{i+16}'
    files.update(x.ROOT/v for v in paths.values())
    for s,names in [(H,'REGISTRATION analysis/INDEPENDENT analysis/CASES'),(T,'REGISTRATION WHEEL_PLAN INDEPENDENT CASES'),
                    (B,'REGISTRATION READOUT_PLAN CASES RESULT INDEPENDENT CONTRAST CONTRAST_INDEPENDENT')]:
        files.update(s/(n+'.json') for n in names.split())
    files.update([R/'t1132_pose_error/T1132_FAIL_1797599981991784247.json',E.parent/'retention_memory/resource_isolation.py',
                  E.parent/'night_20261130_1201/stage1130_resources.py'])
    files.update(E/(n+'.py') for n in 't965_policy t1091_r1_exporter t1091_r1_cold t1102_packet t1130_turn t1098_fit t1098_data t1093_gpu t1096_cold'.split())
    files.update(D/(n+'.md') for n in 'T1091_MIN_REV1_PROTOCOL T1113_ACTOR_DECISION T1129_ENTRY_REPORT T1130_TURN_REPORT T1131_CLEARANCE_REPORT T1132_POSE_ERROR_REPORT'.split())
    new={Path(__file__).resolve(),E/'t1133_independent.py',D/'T1133_HISTORY_PROTOCOL.md'}
    pins={}
    for p in sorted(files|new):
        check(g);k=rel(p);h=x.sha(p)
        if p not in new and p.name not in ('RECEIPT.sha256','SHA256.txt','LOCAL_READBACK.json'):assert prior[k]==h,k
        pins[k]=h
    O.mkdir()
    x.write(REG,dict(paths=paths,pins=pins,split='T1109 seen TRAIN only',prior_status=x.sha(x.ROOT/'stage/docs/RESEARCH_STATUS.md'),
        cap=dict(trajectories=192,frames=1344,comparisons=258048,slow_fast=96,reflected=96,bytes=16*2**20,seconds=210),
        resources=g.stats(),**x.identity(),**BASE))
    print('registered',x.sha(REG))
def verify(reg,g):
    for k,h in reg['pins'].items():
        check(g);assert x.sha(x.ROOT/k)==h,k
def read_inputs(g,paths):
    arr=[];q=[];u=[]
    for k in sorted(paths):
        check(g)
        with (x.ROOT/paths[k]).open('rb') as f:ds=[json.loads(next(f)) for _ in range(7)]
        pack=[d['frame']['packet'] for d in ds]
        for t,d in enumerate(ds):
            f=d['frame']
            assert d['k']==t and f['step']==t*100 and abs(f['time']-t*.2)<1e-10 and len(pack[t])==120
            if t:
                assert d['observation_hash']==x.digest(pack[max(0,t-5):t+1])
                assert np.allclose(pack[t][117:119],ds[t-1]['command']['a'],atol=1e-7,rtol=0)
        arr.append(pack);q.append([d['query'] for d in ds]);u.append([d['command']['a'] for d in ds])
    return np.asarray(arr),np.asarray(q),np.asarray(u)
def extract(dev,pack,q,u,keys):
    t=dev.t;p=dev.tensor(pack)
    z=t.cat([1-p[:,:,:48],p[:,:,48:57],p[:,:,117:119]],2)
    assert z.shape==(192,7,59) and z.is_cuda and z.isfinite().all() and z.dtype==t.float64
    dist=(1-z[:,:,:48])*6
    right=dist[:,:,:5].amin(2);left=dist[:,:,-5:].amin(2)
    aft=t.minimum(right,left)
    bearing=(right[:,1]-left[:,1]).sign();steer=z[:,6,58].sign()
    signals=t.stack([aft[:,0],aft[:,1],aft[:,6],(aft[:,0]-aft[:,1])*5,bearing,steer,bearing*steer],dim=1).cpu().tolist()
    # Each equality class uses the smallest key, making hashes unnecessary for grouping.
    eq=[];beam=[];rest=[]
    for a in range(0,192,16):
        dev.check()
        diff=z[a:a+16,None,:,:]!=z[None,:,:,:]
        beam.append(diff[:,:,:,:48].any(3));rest.append(diff[:,:,:,48:].any(3))
    rays=t.cat(beam);non=t.cat(rest);same=~(rays|non)
    masks={'one':same[:,:,6],'two':same[:,:,5:].all(2),'six':same[:,:,1:].all(2),
           'prefix':same.all(2),'without_beams':(~non).all(2)}
    masks['one_action']=masks['one']&(dev.tensor(u[:,6])[:,None,:]==dev.tensor(u[:,6])[None,:,:]).all(2)
    ids={k:v.to(t.int32).argmax(1).cpu().tolist() for k,v in masks.items()}
    out={}
    for i,k in enumerate(keys):
        y=signals[i]
        out[k]=dict(d_m=y[:3],closing_m_s=y[3],side=int(y[4]),steer=int(y[5]),direction=int(y[6]),
                    group={a:keys[v[i]] for a,v in ids.items()})
    return out,rays.cpu().numpy(),non.cpu().numpy()
def lower(rows,groups):
    d=defaultdict(list)
    for k,y in rows.items():
        if y is not None:d[groups[k]].append((k,y))
    mixed={k:dict(v) for k,v in d.items() if len(set(y for _,y in v))>1}
    return dict(n=sum(map(len,d.values())),classes=len(d),conflicts=len(mixed),involved=sum(map(len,mixed.values())),
        errors=sum(len(v)-max(Counter(v.values()).values()) for v in mixed.values()),members=mixed)
def sign(v):return 0 if abs(v)<=1e-10 else (1 if v>0 else -1)
def join(features,ray,non,q,u,g):
    cards=x.read(H/'REGISTRATION.json')['cards'];cases=x.read(B/'CASES.json');old=x.read(H/'analysis/CASES.json');past=x.read(T/'CASES.json')
    assert len(cards)==64 and len({c['layout'] for c in cards.values()})==8
    data={};keys=sorted(features);pairs={};mirrors={};buckets=defaultdict(list)
    for i,k in enumerate(keys):
        check(g);name,arm=k.split(':');c=cards[name];a=features[k];r=cases[k+':1'];v=r['values']
        assert x.partition(c['layout'])==c['split']=='TRAIN' and old[name][arm]['full']==past[k]['full']
        target=None if v is None else sign(v['actual']-v['coalitions'][1])
        data[k]=dict(speed=c['speed'],rear=None if v is None else int(r['kind']=='event'),full=int(old[name][arm]['full']),
            direction=target,residual_m=None if v is None else v['actual']-v['coalitions'][1],label=r['label'],joint=r['joint'],
            x_miss=bool(r['label']=='FN' and v['coalitions'][1]>=.05),x_false=bool(r['label']=='TN' and v['coalitions'][1]<.05))
        if target is not None:
            tags=['all',arm,name[-1],name[-1]+arm,r['label']]
            if r['joint']=='FN':tags.append('joint_FN')
            if data[k]['x_miss']:tags.append('x_miss')
            if data[k]['x_false']:tags.append('x_false')
            for tag in tags:buckets[tag].append(k)
        if c['speed']==0:
            fast=k.replace('-V0_','-V1_');j=keys.index(fast);b=features[fast]
            fc=cards[fast.split(':')[0]]
            assert abs(c['velocity'][1][1])<abs(fc['velocity'][1][1]) and c['speed']+1==fc['speed']
            assert all(c[t]==fc[t] for t in c if t not in ['velocity','speed'])
            ok=max(a['d_m'][:2]+b['d_m'][:2])<6
            last=max(a['d_m'][2],b['d_m'][2])<6
            pairs[k]=dict(fast=fast,beam=ray[i,j].tolist(),other=non[i,j].tolist(),frame=(ray[i,j]|non[i,j]).tolist(),
                 query=(q[i]!=q[j]).any(1).tolist(),executed=(u[i]!=u[j]).any(1).tolist(),
                 query_delta=np.abs(q[i,6]-q[j,6]).tolist(),early_valid=ok,late_valid=last,
                 early_delta=b['closing_m_s']-a['closing_m_s'],late_delta=a['d_m'][2]-b['d_m'][2])
        if name.endswith('_O'):
            mk=name[:-1]+'M:'+{'L':'R','R':'L','N':'N'}[arm];b=features[mk]
            mirrors[k]=dict(other=mk,side_flip=a['side']==-b['side']!=0,steer_flip=a['steer']==-b['steer']!=0,
                            equal=a['direction']==b['direction']!=0)
    for k,m in mirrors.items():
        a=data[k]['direction'];b=data[m['other']]['direction']
        m['truth_equal']=None if a is None or b is None else a==b
    for k in pairs:
        if k.endswith(':N'):
            for arm in 'LR':
                for a in (k,pairs[k]['fast']):
                    other=a[:-1]+arm
                    assert features[a]['d_m'][:2]==features[other]['d_m'][:2]
    labels={n:{k:r[n] for k,r in data.items()} for n in ['speed','rear','direction','full']}
    floors={m:{n:lower(v,{k:a['group'][m] for k,a in features.items()}) for n,v in labels.items() if m!='one_action' or n=='rear'}
        for m in next(iter(features.values()))['group']}
    stats={}
    for tag,group in buckets.items():
        y=[data[k]['direction'] for k in group]
        stats[tag]=dict(n=len(group),positive=y.count(1),negative=y.count(-1),zero=y.count(0),
            steer=sum(v==features[k]['steer']!=0 for k,v in zip(group,y)),correct=sum(v==features[k]['direction']!=0 for k,v in zip(group,y)))
    assert len(pairs)==len(mirrors)==96 and stats['all']['n']==176 and stats['x_miss']['n']==4 and stats['x_false']['n']==1
    perf={}
    for side in 'OM':
        for arm in 'NLR':
            v=[r for k,r in pairs.items() if k.endswith('_'+side+':'+arm)]
            assert len(v)==16
            perf[side+arm]={n:np.array([r[n] for r in v]).sum(0).tolist() for n in ['beam','other','frame','query','executed']}
            for t in ['early','late']:
                perf[side+arm][t]=dict(valid=sum(r[t+'_valid'] for r in v),correct=sum(r[t+'_valid'] and r[t+'_delta']>0 for r in v),
                      tie=sum(r[t+'_delta']==0 for r in v))
    unique=[k for k in pairs if k.endswith(':N')]
    dual=sum(all(pairs[key]['early_valid'] and pairs[key]['early_delta']>0 for key in [k,k.replace('_O:','_M:')]) for k in unique if '_O:' in k)
    gate=dict(history=all(not floors['prefix'][v]['errors'] for v in ['rear','direction']),order=dual==16,
              direction=stats['all']['correct']==176)
    return dict(rows=data,pairs=pairs,mirrors=mirrors,floors=floors),dict(performance=perf,direction=stats,dual=dual,gates=gate)
def main(g,stack):
    reg=x.read(REG);retired(reg);verify(reg,g)
    assert set(O.iterdir())=={REG}
    for p in [R.parent/'.stage_gpu.lock',R/'.stage_gpu.lock']:
        f=stack.enter_context(p.open('rb'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from t1093_gpu import smi
    from t1098_fit import Device
    assert not smi('compute-apps=pid') and int(smi('gpu=memory.free'))>=3072 and int(smi('gpu=temperature.gpu'))<80
    x.write(O/'START.json',dict(reg=x.sha(REG),**BASE,**x.identity()))
    pack,q,u=read_inputs(g,reg['paths']);dev=Device(g);assert dev.gpu
    stack.enter_context(dev.t.inference_mode());dev.check()
    features,ray,non=extract(dev,pack,q,u,sorted(reg['paths']));dev.check()
    x.write(O/'SIGNALS.json',features)
    body,summary=join(features,ray,non,q,u,g)
    x.write(O/'CASES.json',body)
    x.write(O/'RESULT.json',dict(reg=x.sha(REG),start=x.sha(O/'START.json'),signals=x.sha(O/'SIGNALS.json'),cases=x.sha(O/'CASES.json'),
        frames=1344,pair_frames=258048,resources=dev.summary(),**summary,**x.identity(),**BASE))
    print(summary['gates'],summary['direction']['FN'],summary['direction']['all'])
if __name__=='__main__':
    with x.locked(),(R.parent/'.stage_native_exclusive.lock').open('rb') as fd,contextlib.ExitStack() as stack:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running','--no-legend'],text=True).strip()
        try:
            g=x.Guard()
            if sys.argv[1]=='register':register(g)
            else:assert sys.argv[1]=='main' and not (O/'START.json').exists();main(g,stack)
        except BaseException:
            x.write((O if O.exists() else D)/f'T1133_FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc(),**x.identity(),**BASE));raise
