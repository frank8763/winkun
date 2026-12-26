"""T1297A continuation. Shared displacement feasibility. Scoring after double seal."""
from t1178_control import *
from t1240_response import compare,resource,M
PRE=R/'t1296_half_window'
PROTO=D/'T1297A_PENDING.md'
PRIOR='7b7c5031e42ba8bf498a3669b7df75b12fadfcbd5ca5e5d7fcbe2f256d1091b0'
def freeze():
    assert sha(PROTO)=='2b857daa9bca9d1ebd2feeea1501bbaf8807e9c2f077f7cf8ea860a78a560f9b'
    a=R/'t1297_shared_cone'
    assert bytes_used(a)==1266622 and len(list(a.iterdir()))==8
    reg=a/'REGISTRATION.json'
    assert sha(reg)=='3b45eaf969dfad19e6485887ae29a404d9d5f04d1548fa26e5c0308bdbbe6e06'
    r=load(reg);pins=r['pins'];ids=set(map(tuple,r['retired']))
    assert len(pins)==5782 and sha(a/'FORECAST_EXCEPTION.json')=='112a3a6a7e3401b6ed61de6d5b36747f35345fa41e35071fb116d4a80f4e708b'
    assert not (a/'MAIN_FORECAST_START.json').exists() and not (a/'FORECAST.json').exists()
    for p in a.iterdir():
        v=load(p);ids.add((v['pid'],v['ticks']));pins[rel(p)]=sha(p)
    assert len(ids)==2568 and r['prior_status']==PRIOR
    assert load(a/'FIXTURE.json')['status']=='SIX_EDGE_TESTS'
    for p in [E/'t1297a_pending.py',E/'t1297a_score.py',E/'t1287_attribution.py']:
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    return pins,ids,r['source']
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
        if role in ('SUPPORT','MAIN_FORECAST'):
            assert not (out/'INDEPENDENT_START.json').exists()
            if role=='MAIN_FORECAST':assert load(out/'SUPPORT.json')['wall_ns']<load(out/'MAIN_FORECAST_START.json')['wall_ns']
            from t1297a_pending import pending
            finish(out,role,'PENDING_SUPPORT' if role=='SUPPORT' else 'SHARED_CONE',**pending(out,role,src))
        elif role=='SEAL':
            assert not (out/'INDEPENDENT_START.json').exists()
            files={};values=[]
            for tag,n in [('SUPPORT',0),('MAIN_FORECAST',6774)]:
                p=out/(tag+'.json');v=load(p)
                assert not v['labels_read'] and len(v['data']['arms'])==610 and v['dense_rows']==n and v['endpoint_rows']==6774
                files[rel(p)]=sha(p);values.append(v['data'])
                files.update(v['inputs']);files.update(v['arrays'])
            verify(files)
            finish(out,role,'CONE_SEALED',files=files,stats=compare(*values),dual_dense_forecast=False,labels_read=False)
        elif role in ('INDEPENDENT','MAIN'):
            if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            seal0=load(out/'SEAL.json');verify(seal0['files'])
            assert not seal0['labels_read'] and seal0['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
            from t1297a_score import score
            detail=score(out,role)
            finish(out,role,'CONE_SCORE',**detail,seal=sha(out/'SEAL.json'))
        else:
            assert role=='RESULT'
            a,b=[load(out/(t+'.json')) for t in ('INDEPENDENT','MAIN')]
            assert a['seal']==b['seal']==sha(out/'SEAL.json')
            stat=compare(a['data'],b['data']);ss=compare(a['summary'],b['summary'])
            import numpy as np
            x,y=[np.load(out/(tag+'_PARTS.npy'),mmap_mode='r') for tag in ('INDEPENDENT','MAIN')]
            assert x.shape==y.shape==(4975,5,48) and np.array_equal(x,y)
            dx=np.max(np.abs(np.array([r[2] for r in a['data']['checked_bounds']])-np.array([r[2] for r in b['data']['checked_bounds']])),axis=(0,1))
            assert max(dx)<=1e-9
            s=b['summary']
            assert not s['actor_authorized']
            assert s['full']['rays']==4975*48 and [s['inherited']['counts'][k][1] for k in ('pairs','registered','squares')]==[170,404,58]
            finish(out,role,'OFFLINE_SHARED_CONE_ONLY',audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),
                   compare=stat,bound_max_errors=dx.tolist(),checked=len(a['data']['checked_bounds']),all_ray_categories_equal=True,summary_compare=ss,summary=s,seal=a['seal'])
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1297A','t1297a_pending',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('SUPPORT','MAIN_FORECAST','SEAL','INDEPENDENT','MAIN','RESULT')],
        dict(MiB=156,neutral_steps_per_route=0,decoded_logs=0,live_queries=0,frozen_forwards_per_route=0,
             synthetic=0,prior_fixture=6,independent_dense_repeated=False,scoring_sparse_max=628,witnesses=2,endpoints=3,people=2,rays_per_frame=48,forecast_ticks_per_route=0,score_ticks_per_route=0,forecast_decisions=6774,score_decisions=4975,workers_max=14))
