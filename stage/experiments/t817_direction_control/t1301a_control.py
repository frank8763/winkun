"""T1301A. Pending 3D accounting only. Scoring after double seal."""
from t1178_control import *
from t1240_response import compare,resource,M
PRE=R/'t1301_rear_projection'
PROTO=D/'T1301A_REAR_GEOMETRY.md'
PRIOR='9c9b8b6f4afd00d8cfb6b651ca89c60e579df1dfbc62662b7323bab6e50d45ef'
def freeze():
    assert sha(PROTO)=='2ead6d4753fc33bcefa8eb7b67f683c34a6ba8af01631f8f134340f8030a3fe4'
    ack=PRE/'RECEIPT.sha256'
    pins={rel(ack):'b92b81b1d0e44b3a43dba2910dd37060f4112f27b0aa4adef9a9293046cf9178'}
    for f in (ack,PRE/'SHA256.txt'):
        assert sha(f)==pins[rel(f)]
        for line in f.read_text().splitlines():assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==5974
    verify(pins)
    reg=load(PRE/'REGISTRATION.json')
    ids=set(map(tuple,reg['retired']))
    for p in PRE.glob('*.json'):
        w=load(p) if p.name not in ('INDEPENDENT.json','MAIN.json','RESULT.json','BOUNDARY.json','MAIN_BOUNDARY.json','CHECK_BOUNDARY.json','FORECAST.json','MAIN_FORECAST.json') else None
        if w and 'pid' in w:ids.add((w['pid'],w['ticks']))
    assert len(ids)==2610 and load(PRE/'LOCAL_READBACK.json')['status_after']==PRIOR
    assert not (PRE/'SEAL.json').exists() and not (PRE/'INDEPENDENT_START.json').exists()
    assert load(PRE/'LOCAL_READBACK.json')['scientific_status']=='FAILED_SEAL_NO_SCORING'
    src=reg['source'];assert len(src['tasks'])==672 and len(src['pairs'])==448
    assert all(f+'/ticks.jsonl.gz' in pins for k,f in src['tasks'].values())
    assert all(f+'/decisions.jsonl' in pins for k,f in src['tasks'].values())
    for p in (D/'T1285_RESOURCE_HANDOFF.json',E/'t1288_rays.py',E/'t1297_motion.py',E/'t1301a_geometry.py',E/'t1301_motion.py',E/'t1301_split.py',E/'t1301_score.py',E/'t1300_motion.py',E/'t1300_split.py',E/'t1300_score.py',E/'t1299_motion.py',E/'t1299_split.py',E/'t1299_score.py',E/'t1298_motion.py',E/'t1298_normal.py',E/'t1298_score.py',E/'t1295_motion.py',E/'t1184_wheel.py',E/'t1294_motion.py',E/'t1293_motion.py',E/'t1296_motion.py',E/'t1291_motion.py',E/'t1290_motion.py',E/'t1243_score.py',E/'t1243_geometry.py',E/'t1297_score.py',E/'t1240_response.py',E/'t1165_compare.py',E/'t1178_control.py'):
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
            from t1301a_geometry import fixture
            finish(out,role,'ROTATION_FIXTURES',examples=fixture())
        elif role=='SEAL':
            from t1301a_geometry import source_lock
            assert not (out/'INDEPENDENT_START.json').exists()
            finish(out,role,'BOUND_TO_T1300_ONLY',**source_lock())
        elif role in ('INDEPENDENT','MAIN'):
            if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            seal0=load(out/'SEAL.json');verify(seal0['files'])
            assert not seal0['labels_read'] and not seal0['failed_candidate_used']
            assert seal0['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
            from t1301a_geometry import decompose
            detail=decompose(out,role)
            finish(out,role,'REAR_AXLE_ACCOUNTING',**detail,seal=sha(out/'SEAL.json'))
        else:
            assert role=='RESULT'
            a,b=[load(out/(t+'.json')) for t in ('INDEPENDENT','MAIN')]
            assert a['seal']==b['seal']==sha(out/'SEAL.json')
            ss=compare(a['summary'],b['summary'])
            import numpy as np
            diff={}
            for key,n in [('GEOMETRY',497500),('CUMULATIVE',4975)]:
                g,h=[np.load(out/(tag+'_'+key+'.npy'),mmap_mode='r') for tag in ('INDEPENDENT','MAIN')]
                assert g.shape==h.shape==(n,15)
                dx=np.max(abs(g-h),axis=0);assert np.max(dx)<=1e-9
                diff[key]=dx.tolist()
            s=b['summary']
            assert not s['actor_authorized'] and not s['score_projection_gain']
            assert [s['inherited']['counts'][k][1] for k in ('pairs','registered','squares')]==[170,404,58]
            assert max(s['anchor_error']+s['errors'])<=1e-9 and s['all']['n']==4975
            finish(out,role,'OFFLINE_GEOMETRY_ONLY',audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),
                   differences=diff,summary_compare=ss,summary=s,seal=a['seal'])
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1301A','t1301a_rear_geometry',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('FIXTURE','SEAL','INDEPENDENT','MAIN','RESULT')],
        dict(MiB=176,neutral_steps_per_route=0,max_decoded_logs_per_route=610,max_decisions_per_log=18,max_ticks_per_log=1800,live_queries=0,frozen_forwards_per_route=0,
             synthetic=6,new_forecasts=0,score_ticks_per_route=497500,score_decisions=4975,workers_max=14))
