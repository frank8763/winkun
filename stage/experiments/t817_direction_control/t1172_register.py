"""One registration, two reset checks, one collection and one no-step physical audit."""
from t1162_control import (R,D,E,ROOT,S,LOCKS,locked,load,sha,rel,put,health,verify,retire,who,bytes_used,ticks)
import json,sys,time,os,subprocess,contextlib,traceback,shutil
from collections import Counter
from t1168_io import health
O=R/'t1172_train_vertex'
P=D/'T1172_TRAIN_VERTEX_PROTOCOL.md'
OLD=R/'t1097_returns'
PLAN=R/'t1171_train_tiling'
PRIOR='29e1c6f72e199272f7fd812a7b03323a556f70f7a132009b430131d2b0af5115'
CPU=[*range(8,16),*range(24,32)]
BASE=dict(actor_updates=0,optimizer_steps=0,risk_head_fit=False,q_hat_fit=False,training_authorized=False,
          actor_gate='NO-GO',closed_loop_benefit='NOT_MEASURED',remote='NOT_VERIFIED',new_layouts=0,holdout_rows=0)
def register():
    assert sha(PLAN/'RECEIPT.sha256')=='c2970200f78f01a1476794332f32b3660c952967c23e11b82bd1967040ac2e9b'
    assert sha(P)=='7b264366eb780eb3da9513364fdb7190667964dd9d523dbf381343c0a00d26c6'
    pins={rel(PLAN/'RECEIPT.sha256'):sha(PLAN/'RECEIPT.sha256')}
    for p in (PLAN/'RECEIPT.sha256',PLAN/'SHA256.txt'):
        verify(pins)
        for l in p.read_text().splitlines():assert pins.setdefault(l[66:],l[:64])==l[:64]
    for p in [P,E/'t1172_register.py',E/'t1172_collect.py',E/'t1172_cold.py',E/'t889_resume.py',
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
    retire(ids)
    assert sha(S)==PRIOR==load(PLAN/'LOCAL_READBACK.json')['status_after']
    assert load(PLAN/'RESULT.json')['coverage_collection_eligible']
    a=load(PLAN/'MAIN.json')['findings']
    b=load(PLAN/'INDEPENDENT.json')['findings']
    assert a['hist']==b['hist']
    table=a['table']
    assert all(d['starts']==b['table'][k]['starts'] and d['a']==b['table'][k]['a'] for k,d in table.items())
    jobs=sorted([v,int(k)] for k,d in table.items() for v in d['starts'])
    assert len(jobs)==308 and len(set(map(tuple,jobs)))==308
    raw=load(OLD/'REGISTRATION.json')
    cards={n:raw['cards'][n] for n in a['hist']}
    assert len(cards)==32 and all(x['split']=='TRAIN' for x in cards.values())
    initial={w:load(OLD/w/'RESULT.json')['cards'] for w in ['zero','verify']}
    assert all(initial['zero'][n]==initial['verify'][n] for n in cards)
    put(O/'REGISTRATION.json',dict(**BASE,**who(),task='T1172',prior_status=PRIOR,pins=pins,retired=sorted(ids),
        actor_sha=raw['actor_sha'],cards=cards,initial={n:initial['zero'][n] for n in cards},table=table,jobs=jobs,
        cpus=CPU,management=14,budget=dict(physics=277200,arms=308,reset_queries=64,actor_queries=2772,
        max_bytes=512*2**20,seconds=[150,150,150,600,600]),locks=[rel(p) for p in LOCKS],admission=health()))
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
    env=dict(os.environ,STAGE_T1172_AUTH=rh,STAGE_SERVICE_PID=str(os.getpid()),CUDA_VISIBLE_DEVICES='',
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
                        proc=subprocess.Popen(['taskset','-c',str(cpu),sys.executable,'-B',str(E/'t1172_collect.py'),role,str(i)],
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
        assert sha(S)==PRIOR and not list(R.glob('t1172*'))
        O.mkdir()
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
                    assert res==[dict(cards=r['initial'],physics=0,policy_queries=32)]
                    if phase=='verify':assert sha(O/'zero/RESULT.json')==sha(O/'verify/RESULT.json')
                elif phase=='physical':
                    assert len(res)==16 and sum(z['episodes'] for z in res)==308
                    steps=sum(z['steps'] for z in res)
                    queries=sum(z['policy_queries'] for z in res)
                    assert steps<=277200 and queries<=2772
                    print('actual',steps,queries,flush=True)
                else:
                    stats=[z['stats'] for z in res]
                    totals={k:(max if 'error' in k else sum)(g[k] for g in stats) for k in stats[0]}
                    assert totals['steps']==totals['reward_checks']==steps and totals['frames']==queries
                    assert totals['episodes']==308
                    seen={}
                    outcomes=Counter()
                    for z in res:
                        for key,e in z['cases'].items():
                            n=e['name']
                            assert seen.setdefault(n,e['prefix'])==e['prefix']
                            outcomes[e['terminal']]+=1
                    assert len(seen)==32
                    full=sum(e['rows'][0]['win']['n']==300 for z in res for e in z['cases'].values())
                    assert totals['control_error']<=1e-10 and totals['time_error']<=1e-10
                verify(sealed)
                sealed.update(record(O/phase))
                put(O/(phase+'_PINS.json'),sealed.copy())
                sealed[rel(O/(phase+'_PINS.json'))]=sha(O/(phase+'_PINS.json'))
                assert bytes_used(O)<490*2**20
                print(phase,'verified',len(res),round(time.monotonic()-start,2),flush=True)
            verify(sealed)
            verify(r['pins'])
            assert sha(S)==PRIOR and sha(O/'REGISTRATION.json')==rh and time.monotonic()-start<1650
            put(O/'RESULT.json',dict(**BASE,**health(),status='PASS_CAPTURE_AND_TICK_AUDIT_ONLY',registration=rh,
                 physics=steps,policy_queries=queries,reset_queries=64,independent_forwards=queries,physical_replays=0,
                 complete_k5=full,stats=totals,outcomes=dict(outcomes),same_prefix_starts=len(seen),elapsed=time.monotonic()-start,
                 attempts=dict(zero=1,verify=1,physical=1,cold=1),audit=sha(O/'cold_PINS.json')))
            print('AUDITED',sha(O/'RESULT.json'),totals,dict(outcomes),flush=True)
        except BaseException:
            put(O/f'FAILURE_{time.time_ns()}.json',dict(**BASE,**who(),phase=phase,error=traceback.format_exc(),
                ledger_steps=sum(p.stat().st_size for p in O.glob('physical/slot*/steps.u8'))))
            raise
if __name__=='__main__':run()
