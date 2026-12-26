"""T1287. Six-frame continuation drive increments. Scoring after double seal."""
from t1178_control import *
from t1240_response import compare,resource,M
PRE=R/'t1286_drive_increments'
PROTO=D/'T1287_DRIVE_ATTRIBUTION.md'
PRIOR='7691feefa4644420bc229dd2cc23df04b5d16dad78461185b891c50869fd3aec'
def freeze():
    assert sha(PROTO)=='4ecbd6e7e3e27b8d8e355952fc60815a2095c462f0a04fbdc0b836382511310e'
    ack=PRE/'RECEIPT.sha256'
    pins={rel(ack):'32a010087f3a892187b817c5b36d6592d78a43f9e159b70f341730750606f7be'}
    for f in (ack,PRE/'SHA256.txt'):
        assert sha(f)==pins[rel(f)]
        for line in f.read_text().splitlines():assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==5353
    verify(pins)
    reg=load(PRE/'REGISTRATION.json')
    ids=set(map(tuple,reg['retired']))
    for p in PRE.glob('*.json'):
        w=load(p) if p.name not in ('INDEPENDENT.json','MAIN.json','RESULT.json','BOUNDARY.json','MAIN_BOUNDARY.json','CHECK_BOUNDARY.json','FORECAST.json','MAIN_FORECAST.json') else None
        if w and 'pid' in w:ids.add((w['pid'],w['ticks']))
    assert len(ids)==2419 and load(PRE/'LOCAL_READBACK.json')['status_after']==PRIOR
    src=reg['source'];assert len(src['tasks'])==672 and len(src['pairs'])==448
    assert all(f+'/ticks.jsonl.gz' in pins for k,f in src['tasks'].values())
    assert all(f+'/decisions.jsonl' in pins for k,f in src['tasks'].values())
    for p in (D/'T1285_RESOURCE_HANDOFF.json',E/'t1287_attribution.py',E/'t1287_main.py',E/'t1287_cold.py',E/'t1287_predict.py',E/'t1287_score.py',E/'t1240_response.py',E/'t1165_compare.py',E/'t1178_control.py'):
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    return pins,ids,src
import multiprocessing as mp
CPUS=[8,9,10,11,12,13,15]
def child(pipe,core,out,cold,scoring):
    try:
        os.sched_setaffinity(0,{core});os.environ['CUDA_VISIBLE_DEVICES']=''
        pipe.send(('ready',who()))
        jobs=pipe.recv()
        if scoring:
            from t1287_score import decode
            result=decode(jobs,cold,out)
        else:
            raise AssertionError('only scoring pool')
        pipe.send(('done',result))
    except BaseException:
        try:pipe.send(('error',traceback.format_exc()))
        except BaseException:pass
        raise
    finally:pipe.close()
def parallel(out,role,cold,jobs,scoring=False):
    from multiprocessing.connection import wait
    ctx=mp.get_context('spawn')
    cpus=CPUS+([24,25,26,27,28,29,31] if health()['available_memory']>=10*2**30 else [])
    links=[];children=[];ident=[];outcomes={};deadline=time.monotonic()+125
    try:
        for core in cpus:
            p,c=ctx.Pipe()
            proc=ctx.Process(target=child,args=(c,core,out,cold,scoring))
            proc.start();c.close();links.append(p);children.append(proc)
        for core,proc,link in zip(cpus,children,links):
            assert link.poll(max(0.,deadline-time.monotonic()))
            header,me=link.recv()
            assert header=='ready' and me['cpu']==[core] and me['pid']==proc.pid and me['ticks']==ticks(proc.pid)
            put(out/f'{role}_WORKER_{core:02}.json',me);ident.append(me)
        health()
        for j,link in enumerate(links):link.send(jobs[j::len(links)])
        pending=set(links)
        while pending:
            for link in wait(pending,timeout=1.5):
                tag,data=link.recv()
                if tag!='done':raise RuntimeError(data)
                outcomes[links.index(link)]=data;pending.remove(link)
            if time.monotonic()>deadline:raise TimeoutError('worker deadline')
            if pending:health()
        for proc in children:
            proc.join(6);assert proc.exitcode==0
        retire([(m['pid'],m['ticks']) for m in ident])
        return [outcomes[i] for i in range(len(cpus))]
    finally:
        for pipe in links:pipe.close()
        for proc in children:
            if proc.is_alive():proc.terminate()
        for proc in children:proc.join(1.)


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
            from t1287_predict import fixture
            finish(out,role,'FOUR_EDGE_TESTS',examples=fixture())
        elif role in ('FORECAST','MAIN_FORECAST'):
            assert not (out/'INDEPENDENT_START.json').exists()
            if role=='MAIN_FORECAST':assert load(out/'FORECAST.json')['wall_ns']<load(out/'MAIN_FORECAST_START.json')['wall_ns']
            from t1287_predict import pre
            finish(out,role,'PROJECTED_RESPONSE',**pre(src,out,role,parallel))
        elif role=='SEAL':
            assert not (out/'INDEPENDENT_START.json').exists()
            files={};values=[]
            import numpy as np
            for tag in ['FORECAST','MAIN_FORECAST']:
                p=out/(tag+'.json');v=load(p)
                assert not v['labels_read'] and len(v['data']['arms'])==610 and v['forecast_steps']==738400
                assert v['offline_actor_forwards']==28 and v['internal_steps']==2600
                files[rel(p)]=sha(p);values.append(v['data'])
                files.update(v['inputs']);files.update(v['arrays'])
            verify(files)
            x,y=[np.load(out/(tag+'_DRIVE.npy'),mmap_mode='r',allow_pickle=False) for tag in ['FORECAST','MAIN_FORECAST']]
            assert x.shape==y.shape==(738400,24)
            diff=np.abs(x-y).max(0).tolist();assert max(diff)<=1e-9 and np.array_equal(x[:,12:14],y[:,12:14]) and np.array_equal(x[:,20:22],y[:,20:22])
            finish(out,role,'DRIVE_SEALED',files=files,stats=compare(*values),series_error=diff,labels_read=False)
        elif role in ('INDEPENDENT','MAIN'):
            if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            seal0=load(out/'SEAL.json');verify(seal0['files'])
            assert not seal0['labels_read'] and seal0['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
            from t1287_score import score
            detail=score(out,role,parallel)
            finish(out,role,'THREE_REWARD_SCORE',**detail,seal=sha(out/'SEAL.json'))
        else:
            assert role=='RESULT'
            a,b=[load(out/(t+'.json')) for t in ('INDEPENDENT','MAIN')]
            assert a['seal']==b['seal']==sha(out/'SEAL.json')
            stat=compare(a['data'],b['data']);ss=compare(a['summary'],b['summary'])
            import numpy as np
            x,y=[np.load(out/(tag+'_PARTS.npy'),mmap_mode='r') for tag in ('INDEPENDENT','MAIN')]
            assert x.shape==y.shape==(738400,13)
            dx=np.zeros(13)
            for j in range(0,len(x),30000):
                dx=np.maximum(dx,abs(x[j:j+30000]-y[j:j+30000]).max(0))
            assert max(dx)<=1e-9,dx
            s=b['summary']
            assert not s['actor_authorized']
            assert [s['tables'][k]['n'] for k in ('pairs','registered','squares')]==[170,404,58]
            finish(out,role,'OFFLINE_ATTRIBUTION_ONLY',audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),
                   compare=stat,stepwise=dx.tolist(),summary_compare=ss,summary=s,seal=a['seal'])
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1287','t1287_drive_attribution',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('FIXTURE','FORECAST','MAIN_FORECAST','SEAL','INDEPENDENT','MAIN','RESULT')],
        dict(MiB=560,neutral_steps_per_route=2600,logs_cold=610,logs_main=610,live_queries=0,frozen_forwards_per_route=28,logged_forwards_per_route=28,coalitions_per_route=384,ray_tests_per_route=96,synthetic=4,forecast_terms=3,active_steps=547521,
             pairs=640,squares=64,forecast_steps=738400,workers_max=14))
