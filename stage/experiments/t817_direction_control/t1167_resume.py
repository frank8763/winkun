"""Resume the unentered reset phase. The original registration remains authoritative."""
import json
from t1167_continue import (R,D,E,O,ROOT,PLAN,CPU,PRIOR,BASE,FAILED,health,record,who,locked,retire,load,sha,rel,
     verify,put,bytes_used,S,sys,time,os,subprocess,contextlib,traceback,shutil,Counter)
RH='00dc1f9f94b7a6d6c9f7f187ab47ed6eae9ffb97cb68fd956a6806eb1226697e'
def unused_reset():
    from t1167_collect import Guard,run
    p=O/'zero'
    assert sha(O/'REGISTRATION.json')==RH==os.environ['STAGE_T1167_AUTH']
    meta=load(p/'RESUME_START.json')
    assert meta['auth']==RH and not (p/'IDENTITY.json').exists()
    guard=Guard(14,meta)
    guard.check(True)
    put(p/'IDENTITY.json',dict(**who(),role='zero',auth=RH))
    result=run('zero',0,14,p,load(O/'REGISTRATION.json'),guard)
    guard.check(True)
    put(p/'RESULT.json',result)
def supervise(role,rh):
    import t988_workers as w
    assert tuple(CPU)==w.CPUS and w.topology()==CPU
    is_batch=role in ('cold','physical')
    start=time.monotonic()
    until=start+(600 if is_batch else 150)
    p=O/role
    tag='RESUME_' if role=='zero' else ''
    if not tag:p.mkdir()
    else:until=min(until,load(p/'START.json')['until'])
    put(p/(tag+'START.json'),dict(**health(),auth=rh,until=until))
    env=dict(os.environ,STAGE_T1167_AUTH=rh,STAGE_SERVICE_PID=str(os.getpid()),CUDA_VISIBLE_DEVICES='',
             STAGE_PROCESS_CPU='14',NUMEXPR_NUM_THREADS='1',PYOPENGL_PLATFORM='egl',MUJOCO_GL='egl',
             LIBGL_ALWAYS_SOFTWARE='1',__EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/50_mesa.json',
             EGL_PLATFORM='surfaceless',GALLIUM_DRIVER='llvmpipe',LP_NUM_THREADS='1')
    batches=w.batch_plan(w.available_gib()) if is_batch else [range(1)]
    assert batches and w.available_gib()>=5
    count=0
    results=[]
    with (p/(tag+'MONITOR.jsonl')).open('x') as logfile:
        def log(kind,**data):logfile.write(json.dumps([time.time_ns(),kind,data])+'\n');logfile.flush()
        for wave in batches:
            children=[]
            with contextlib.ExitStack() as stack:
                def sample():
                    nonlocal count
                    assert os.sched_getaffinity(0)=={14} and not (O/'STOP').exists() and time.monotonic()<until
                    assert w.available_gib()>4 and shutil.disk_usage(ROOT).free>40*2**30
                    free,_=w._resources()
                    count+=1
                    for c in children:
                        if c.cpu%16 not in free or 14 not in free:c.pause(log)
                        else:c.reconcile(free,log)
                    assert all(c.p.poll() in (None,0) for c in children),'failed worker; see role logs'
                    return free
                procs=[]
                try:
                    for i in wave:
                        while sample()!=w.CORES:time.sleep(.1)
                        slot=i if is_batch else CPU.index(14)
                        cpu=CPU[slot]
                        f=stack.enter_context((p/(tag+f'worker{i}.log')).open('xb'))
                        proc=subprocess.Popen(['taskset','-c',str(cpu),sys.executable,'-B',str(E/('t1167_resume.py' if tag else 't1167_collect.py')),role,str(i)],
                              stdout=f,stderr=f,env=env)
                        procs.append(proc)
                        c=w.Child(proc,slot,stack)
                        children.append(c)
                        log('spawn',**c.identity)
                    while any(q.poll() is None for q in procs):
                        sample()
                        time.sleep(.02)
                    for i,c in zip(wave,children,strict=True):
                        log('exit',**c.identity,code=c.p.returncode)
                        assert c.p.returncode==0
                        folder=p/f'slot{i}' if is_batch else p
                        k=load(folder/'IDENTITY.json')
                        assert k['cpu']==[c.cpu] and k['pid']==c.p.pid and str(k['ticks'])==str(c.ticks) and k['auth']==rh
                        retire([(k['pid'],k['ticks'])])
                        results.append(load(folder/'RESULT.json'))
                finally:
                    for q in procs:
                        if q.poll() is None:q.kill()
                    for q in procs:q.wait()
    assert time.monotonic()<until
    put(p/'END.json',dict(**health(),waves=list(map(list,batches)),samples=count,elapsed=time.monotonic()-start))
    return results
def run():
    start=time.monotonic()
    with locked():
        health()
        assert sha(S)==PRIOR and sha(O/'REGISTRATION.json')==RH
        r=load(O/'REGISTRATION.json')
        retire(r['retired']+[(r['pid'],r['ticks'])])
        verify(r['pins'])
        failure=O/'FAILURE_1797735870554847203.json'
        assert set(O.iterdir())=={O/'REGISTRATION.json',O/'zero',FAILED,failure}
        assert sha(failure)=='47df3935304ba595e574aab7c326f01d01027a9b2f64aa0521fc8e07a89dcace'
        assert sha(O/'zero/START.json')=='6348b7a5a37219396c593c0aa0491203ce0727a2d47bacd4ee0e27e24757282a'
        assert sorted((f.name,f.stat().st_size) for f in (O/'zero').iterdir())==[('MONITOR.jsonl',0),('START.json',821),('worker0.log',0)]
        assert load(failure)['ledger_steps']==0 and load(failure)['phase']=='zero'
        pins=record(O)
        for p in [E/'t1167_resume.py',D/'T1167_ZERO_HANDOFF.md']:pins[rel(p)]=sha(p)
        put(O/'CONTINUATION.json',dict(**who(),auth=RH,reset_events_before=0,original_pins=pins,remaining=r['budget']))
        pins[rel(O/'CONTINUATION.json')]=sha(O/'CONTINUATION.json')
        phase='zero'
        rh=RH
        try:
            sealed=pins.copy()
            for phase in ('zero','verify','physical','cold'):
                assert sha(O/'REGISTRATION.json')==rh and sha(S)==PRIOR
                verify(r['pins'])
                verify(sealed)
                res=supervise(phase,rh)
                if phase in ('zero','verify'):
                    assert res==[dict(cards=r['initial'],physics=0,policy_queries=72)]
                    if phase=='verify':assert sha(O/'zero/RESULT.json')==sha(O/'verify/RESULT.json')
                elif phase=='physical':
                    assert len(res)==16 and sum(z['episodes'] for z in res)==572
                    steps=sum(z['steps'] for z in res)
                    queries=sum(z['policy_queries'] for z in res)
                    assert steps<=514800 and queries<=5148
                    print('actual',steps,queries,flush=True)
                else:
                    stats=[z['stats'] for z in res]
                    totals={k:(max if 'error' in k else sum)(g[k] for g in stats) for k in stats[0]}
                    assert totals['steps']==totals['reward_checks']==steps and totals['frames']==queries
                    assert totals['episodes']==572
                    seen={}
                    outcomes=Counter()
                    for z in res:
                        for key,e in z['cases'].items():
                            n=e['name']
                            assert seen.setdefault(n,e['prefix'])==e['prefix']
                            outcomes[e['terminal']]+=1
                    assert len(seen)==72
                verify(sealed)
                sealed.update(record(O/phase))
                put(O/(phase+'_PINS.json'),sealed.copy())
                sealed[rel(O/(phase+'_PINS.json'))]=sha(O/(phase+'_PINS.json'))
                assert bytes_used(O)<740*2**20
                print(phase,'verified',len(res),round(time.monotonic()-start,2),flush=True)
            verify(sealed)
            verify(r['pins'])
            assert sha(S)==PRIOR and sha(O/'REGISTRATION.json')==rh and time.monotonic()-start<1650
            put(O/'RESULT.json',dict(**BASE,**health(),status='PASS_CAPTURE_AND_TICK_AUDIT_ONLY',registration=rh,
                 physics=steps,policy_queries=queries,reset_queries=144,independent_forwards=queries,physical_replays=0,
                 stats=totals,outcomes=dict(outcomes),same_prefix_starts=len(seen),elapsed=time.monotonic()-start,
                 attempts=dict(zero=1,verify=1,physical=1,cold=1),audit=sha(O/'cold_PINS.json')))
            print('AUDITED',sha(O/'RESULT.json'),totals,dict(outcomes),flush=True)
        except BaseException:
            put(O/f'FAILURE_{time.time_ns()}.json',dict(**BASE,**who(),phase=phase,error=traceback.format_exc(),
                ledger_steps=sum(p.stat().st_size for p in O.glob('physical/slot*/steps.u8'))))
            raise
if __name__=='__main__':
    if len(sys.argv)==1:run()
    else:
        assert sys.argv[1:]==['zero','0']
        unused_reset()
