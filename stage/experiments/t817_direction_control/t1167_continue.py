"""One registration, two reset checks, one collection and one no-step physical audit."""
from t1162_control import (R,D,E,ROOT,S,LOCKS,locked,load,sha,rel,put,health,verify,retire,who,bytes_used,ticks)
import sys,time,os,subprocess,contextlib,traceback,shutil
from collections import Counter
O=R/'t1167_train_capture'
P=D/'T1167_TRAIN_CAPTURE_PROTOCOL.md'
OLD=R/'t1097_returns'
PLAN=R/'t1166_train_cover'
PRIOR='f564271707c854b959e920d4f26ec39709b750132a7f6de1dc5c0229c3d1c30d'
CPU=[*range(8,16),*range(24,32)]
BASE=dict(actor_updates=0,optimizer_steps=0,risk_head_fit=False,q_hat_fit=False,training_authorized=False,
          actor_gate='NO-GO',closed_loop_benefit='NOT_MEASURED',remote='NOT_VERIFIED',new_layouts=0,holdout_rows=0)
FAILED=O/'FAILURE_1797735828374388460.json'
from t1162_control import health as strict_snapshot
def health():
    until=time.monotonic()+30
    while True:
        try:return strict_snapshot()
        except RuntimeError as exc:
            if str(exc)!='Other research line overlaps Stage physical cores' or time.monotonic()>=until:raise
            time.sleep(.5)

def register():
    assert sha(PLAN/'RECEIPT.sha256')=='f715fd63670c10189e4ffe70ab26a0154f8f84bb568fee52af3353318d8cae59'
    assert sha(P)=='ec6958691a94ef20497121d46fe34edf7ba3a37817588db874b7be6141a0d34c'
    pins={rel(PLAN/'RECEIPT.sha256'):sha(PLAN/'RECEIPT.sha256')}
    for p in (PLAN/'RECEIPT.sha256',PLAN/'SHA256.txt'):
        verify(pins)
        for l in p.read_text().splitlines():assert pins.setdefault(l[66:],l[:64])==l[:64]
    for p in [FAILED,D/'T1167_REGISTRATION_HANDOFF.md',E/'t1167_continue.py',P,E/'t1167_register.py',E/'t1167_collect.py',E/'t1167_cold.py',E/'t889_resume.py',
              E/'global_static_wide8_switch.py',E/'t1091_r1_export_contract_validator.py',
              E.parent/'t786_ppo_retention_baseline/t786_learner.py',E.parent/'t786_ppo_retention_baseline/t786_contract.py']:
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    verify(pins)
    ids=set(map(tuple,load(PLAN/'REGISTRATION.json')['retired']))
    for p in PLAN.glob('*.json'):
        v=load(p)
        if v.get('ticks'):ids.add((v['pid'],v['ticks']))
    for p in [OLD/'physical/START.json',*sorted((OLD/'physical').glob('slot*/START.json'))]:
        z=load(p)
        ids.add((z['pid'],int(z['ticks'])))
        pins[rel(p)]=sha(p)
    ids.add((367556,24172558))
    retire(ids)
    assert sha(S)==PRIOR==load(PLAN/'LOCAL_READBACK.json')['status_after']
    assert load(PLAN/'RESULT.json')['coverage_collection_eligible']
    a=load(PLAN/'MAIN.json')['findings']
    b=load(PLAN/'INDEPENDENT.json')['findings']
    assert a['hist']==b['hist']
    table=a['table']
    jobs=sorted([v,int(k)] for k,d in table.items() for v in d['starts'])
    assert len(jobs)==572 and len(set(map(tuple,jobs)))==572
    raw=load(OLD/'REGISTRATION.json')
    cards={n:raw['cards'][n] for n in a['hist']}
    assert len(cards)==72 and all(x['split']=='TRAIN' for x in cards.values())
    initial={w:load(OLD/w/'RESULT.json')['cards'] for w in ['zero','verify']}
    assert all(initial['zero'][n]==initial['verify'][n] for n in cards)
    put(O/'REGISTRATION.json',dict(**BASE,**who(),task='T1167',prior_status=PRIOR,pins=pins,retired=sorted(ids),
        actor_sha=raw['actor_sha'],cards=cards,initial={n:initial['zero'][n] for n in cards},table=table,jobs=jobs,
        cpus=CPU,management=14,budget=dict(physics=514800,arms=572,reset_queries=144,actor_queries=5148,
        max_bytes=768*2**20,seconds=[150,150,150,600,600]),locks=[rel(p) for p in LOCKS],admission=health()))
    return sha(O/'REGISTRATION.json')
def record(folder):
    return {rel(p):sha(p) for p in sorted(folder.rglob('*')) if p.is_file()}
def supervise(role,rh):
    import t988_workers as w
    assert tuple(CPU)==w.CPUS and w.topology()==CPU
    is_batch=role in ('cold','physical')
    start=time.monotonic()
    until=start+(600 if is_batch else 150)
    p=O/role
    p.mkdir()
    put(p/'START.json',dict(**health(),auth=rh,until=until))
    env=dict(os.environ,STAGE_T1167_AUTH=rh,STAGE_SERVICE_PID=str(os.getpid()),CUDA_VISIBLE_DEVICES='',
             STAGE_PROCESS_CPU='14',NUMEXPR_NUM_THREADS='1',PYOPENGL_PLATFORM='egl',MUJOCO_GL='egl',
             LIBGL_ALWAYS_SOFTWARE='1',__EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/50_mesa.json',
             EGL_PLATFORM='surfaceless',GALLIUM_DRIVER='llvmpipe',LP_NUM_THREADS='1')
    batches=w.batch_plan(w.available_gib()) if is_batch else [range(1)]
    assert batches and w.available_gib()>=5
    count=0
    results=[]
    with (p/'MONITOR.jsonl').open('x') as logfile:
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
                        f=stack.enter_context((p/f'worker{i}.log').open('xb'))
                        proc=subprocess.Popen(['taskset','-c',str(cpu),sys.executable,'-B',str(E/'t1167_collect.py'),role,str(i)],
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
        assert sha(S)==PRIOR and list(R.glob('t1167*'))==[O] and list(O.iterdir())==[FAILED]
        assert sha(FAILED)=='77568772dfc0dcf3bef0c97a572f0ee9273d43a81c0d93f7f1234dbb8da6c161'
        assert sha(E/'t1167_register.py')=='7f524adfa2d2cf47e2e55faacd1db856c0b39dabd00183593f6c02784c1589fe'
        assert sha(E/'t1167_collect.py')=='9e4e1639336ab2eed475658922d8c7ff1de9fa7fa523934409902f286afbbed9'
        assert sha(E/'t1167_cold.py')=='20ee75a53f056318b5be923e265174f9aebdef641a1e6cc6f567a3c8ef152644'
        assert load(FAILED)['ledger_steps']==0 and load(FAILED)['phase']=='register'
        retire([(367556,24172558)])
        phase='register'
        try:
            rh=register()
            r=load(O/'REGISTRATION.json')
            print('REGISTERED',rh,len(r['pins']),len(r['retired']),flush=True)
            assert time.monotonic()-start<150
            sealed={}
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
if __name__=='__main__':run()
