"""T1305. Conditional bounds for lateral-motion errors. Scoring after double seal."""
from t1178_control import *
from t1240_response import compare,resource,M
PRE=R/'t1304_front_chord'
PROTO=D/'T1305_LATERAL_BUDGET.md'
PRIOR='51a42b9f3fc5bd105168c5dc5fef1a77666e8053b97488bab1c130ff0f500302'
def freeze():
    assert sha(PROTO)=='ebe6359f0c10762e266123920abbd188aafa63ed8568f13be0f94836f767006d'
    ack=PRE/'RECEIPT.sha256'
    pins={rel(ack):'9714475d1c17f02597ba2c8981da53640063f7df464bef1beaa3e93f532911bf'}
    for f in (ack,PRE/'SHA256.txt'):
        assert sha(f)==pins[rel(f)]
        for line in f.read_text().splitlines():assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==6158
    verify(pins)
    reg=load(PRE/'REGISTRATION.json')
    ids=set(map(tuple,reg['retired']))
    for p in PRE.glob('*.json'):
        w=load(p) if p.name not in ('INDEPENDENT.json','MAIN.json','RESULT.json','BOUNDARY.json','MAIN_BOUNDARY.json','CHECK_BOUNDARY.json','FORECAST.json','MAIN_FORECAST.json') else None
        if w and 'pid' in w:ids.add((w['pid'],w['ticks']))
    assert len(ids)==2672 and load(PRE/'LOCAL_READBACK.json')['status_after']==PRIOR
    src=reg['source'];assert len(src['tasks'])==672 and len(src['pairs'])==448
    assert all(f+'/ticks.jsonl.gz' in pins for k,f in src['tasks'].values())
    assert all(f+'/decisions.jsonl' in pins for k,f in src['tasks'].values())
    for p in (D/'T1285_RESOURCE_HANDOFF.json',E/'t1288_rays.py',E/'t1297_motion.py',E/'t1305_limits.py',E/'t1305_score.py',E/'t1304_motion.py',E/'t1304_split.py',E/'t1304_score.py',E/'t1303_motion.py',E/'t1303_split.py',E/'t1303_score.py',E/'t1302_motion.py',E/'t1302_split.py',E/'t1302_score.py',E/'t1301_motion.py',E/'t1301_split.py',E/'t1301_score.py',E/'t1300_motion.py',E/'t1300_split.py',E/'t1300_score.py',E/'t1299_motion.py',E/'t1299_split.py',E/'t1299_score.py',E/'t1298_motion.py',E/'t1298_normal.py',E/'t1298_score.py',E/'t1295_motion.py',E/'t1184_wheel.py',E/'t1294_motion.py',E/'t1293_motion.py',E/'t1296_motion.py',E/'t1291_motion.py',E/'t1290_motion.py',E/'t1243_score.py',E/'t1243_geometry.py',E/'t1297_score.py',E/'t1240_response.py',E/'t1165_compare.py',E/'t1178_control.py'):
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    return pins,ids,src
def admit():
    # Yield between unstarted phases without redispatch or extending any computation.
    until=time.monotonic()+180
    while isolation.snapshot()['overlap']:
        if time.monotonic()>=until:raise RuntimeError('Resource overlap: unstarted phase withheld')
        time.sleep(2)
    return health()
def launch(name, directory, protocol, prior, freeze, routes, details):
    """Register once, then isolate each named computation in a fresh process."""
    out=R/directory
    signal.signal(signal.SIGALRM,timeout)
    signal.alarm(150)
    with locked():
        initial=health()
        assert not list(R.glob(name.lower()+'*')) and not list(D.glob(name+'*FAIL*'))
        assert sha(S)==prior
        phase='registration'
        out.mkdir()
        try:
            pins,ids,extra=freeze()
            for p in [protocol,Path(__file__).resolve(),E.parent/'retention_memory/resource_isolation.py',
                      E.parent/'night_20261130_1201/stage1130_resources.py',ROOT/'run_stage.sh',
                      *[E/f for _,f in routes]]:
                assert pins.setdefault(rel(p),sha(p))==sha(p)
            verify(pins)
            retire(ids)
            reg=dict(**BASE,task=name,protocol=rel(protocol),prior_status=prior,pins=pins,
                     retired=sorted(ids),sec_per_stage=150,max_bytes=details['MiB']*2**20,
                     locks=[rel(p) for p in LOCKS],admission=initial,details=details,source=extra,
                     roles=routes,**who())
            put(out/'REGISTRATION.json',reg)
            rh=sha(out/'REGISTRATION.json')
            print('REGISTERED',name,rh,len(pins),len(ids),flush=True)
            completed={}
            for phase,file in routes:
                signal.alarm(0)
                assert not (out/'STOP').exists() and sha(S)==prior
                assert sha(out/'REGISTRATION.json')==rh
                admit()
                verify(pins)
                verify(completed)
                before=admit()
                put(out/(phase+'_START.json'),dict(**before,registration=rh,code_sha256=sha(E/file)))
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=DEVICE if phase.startswith(('MAIN','CHECK')) else '',
                         CUBLAS_WORKSPACE_CONFIG=':4096:8',CUDA_CACHE_DISABLE='1',TORCH_DEVICE_BACKEND_AUTOLOAD='0',STAGE_EVIDENCE_DIR=str(out),
                         STAGE_REG_HASH=rh,STAGE_ROLE=phase)
                t=time.monotonic()
                subprocess.run([sys.executable,'-B',str(E/file)],env=env,check=True,timeout=150)
                target=out/(phase+'.json')
                raw=load(target)
                retire([(raw['pid'],raw['ticks'])])
                assert raw['role']==phase and raw['registration']==rh and raw['cpu']==[14]
                assert all(raw[k]==v for k,v in BASE.items())
                completed[rel(target)]=sha(target)
                for k,h in raw.get('arrays',{}).items():
                    assert k not in completed and (ROOT/k).parent==out and k.endswith('.npy') and sha(ROOT/k)==h
                    completed[k]=h
                print(phase,raw['status'],round(time.monotonic()-t,3),sha(target),flush=True)
                assert bytes_used(out)<(details['MiB']-4)*2**20
            admit()
            signal.alarm(150)
            phase='postcheck'
            verify(pins)
            verify(completed)
            assert sha(S)==prior and sha(out/'REGISTRATION.json')==rh
            put(out/'CLOSEOUT.json',dict(**BASE,**health(),completed=completed,registration=rh,
                 attempts={k:1 for k,_ in routes},bytes_before_close=bytes_used(out)))
        except BaseException:
            put(out/('FAILURE_'+str(time.time_ns())+'.json'),dict(phase=phase,trace=traceback.format_exc(),**BASE,**who()))
            raise
        finally:
            signal.alarm(0)


def work(role):
    out=start(role)
    try:
        src=load(out/'REGISTRATION.json')['source']
        if role=='FIXTURE':
            from t1305_limits import fixture
            finish(out,role,'SIX_EDGE_TESTS',examples=fixture())
        elif role in ('FORECAST','MAIN_FORECAST'):
            assert not (out/'INDEPENDENT_START.json').exists()
            if role=='MAIN_FORECAST':assert load(out/'FORECAST.json')['wall_ns']<load(out/'MAIN_FORECAST_START.json')['wall_ns']
            from t1305_limits import forecast
            finish(out,role,'LATERAL_BUDGET',**forecast(out,role,src))
        elif role=='SEAL':
            assert not (out/'INDEPENDENT_START.json').exists()
            files={};values=[]
            import numpy as np
            for tag in ['FORECAST','MAIN_FORECAST']:
                p=out/(tag+'.json');v=load(p)
                assert not v['labels_read'] and len(v['data']['arms'])==610 and v['frames']==610
                files[rel(p)]=sha(p);values.append(v['data'])
                files.update(v['inputs']);files.update(v['arrays'])
            verify(files)
            a,b=[np.load(out/(tag+'_LIMITS.npy'),mmap_mode='r') for tag in ('FORECAST','MAIN_FORECAST')]
            assert a.shape==b.shape==(677400,5)
            diff=np.max(abs(a-b),axis=0).tolist();assert max(diff)<=1e-9
            finish(out,role,'LATERAL_BUDGET_SEALED',bounds_error=diff,files=files,stats=compare(*values),labels_read=False)
        elif role in ('INDEPENDENT','MAIN'):
            if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            seal0=load(out/'SEAL.json');verify(seal0['files'])
            assert not seal0['labels_read'] and seal0['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
            from t1305_score import score
            detail=score(out,role)
            finish(out,role,'LATERAL_BUDGET_SCORE',**detail,seal=sha(out/'SEAL.json'))
        else:
            assert role=='RESULT'
            a,b=[load(out/(t+'.json')) for t in ('INDEPENDENT','MAIN')]
            assert a['seal']==b['seal']==sha(out/'SEAL.json')
            stat=compare(a['data'],b['data']);ss=compare(a['summary'],b['summary'])
            import numpy as np
            x,y=[np.load(out/(tag+'_PARTS.npy'),mmap_mode='r') for tag in ('INDEPENDENT','MAIN')]
            assert x.shape==y.shape==(497500,20)
            dx=np.max(abs(x-y),axis=0);assert np.max(dx)<=1e-9
            s=b['summary']
            assert not s['actor_authorized']
            assert s['full']['rays']==4975*48 and [s['inherited']['counts'][k][1] for k in ('pairs','registered','squares')]==[170,404,58]
            finish(out,role,'OFFLINE_LATERAL_BUDGET_ONLY',audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),
                   compare=stat,stepwise=dx.tolist(),summary_compare=ss,summary=s,seal=a['seal'])
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1305','t1305_lateral_budget',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('FIXTURE','FORECAST','MAIN_FORECAST','SEAL','INDEPENDENT','MAIN','RESULT')],
        dict(MiB=352,neutral_steps_per_route=0,decoded_logs=0,live_queries=0,frozen_forwards_per_route=0,
             synthetic=6,new_predictions=0,new_rays=0,derivative_rows_per_route=677400,score_ticks_per_route=497500,reference_decisions=6774,score_decisions=4975,workers_max=14))
