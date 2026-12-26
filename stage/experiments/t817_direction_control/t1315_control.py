"""Single-use T1315 runner. Never starts a past command. Native workers cannot optimize."""
from t1178_control import *
from t1315_algebra import *
import t965_policy as net

PRE=R/'t1314_receipt_bound'
PRIOR='fcfae9c2f518ca9d3d5816dbccca99797bf6ddf584309887281e6199b40e89d0'
STAGES=['FIXTURE','ZERO_COLD','ZERO_MAIN','TRAIN','TRAIN_AUDIT','COLD_TRAIN','MAIN_TRAIN','UPDATE','EVAL','EVAL_AUDIT','COLD_EVAL','MAIN_EVAL']
def inputs():
    ack=PRE/'RECEIPT.sha256'
    assert sha(ack)=='78df413a40865745bb2e345eb9f6cb01a0bfb60dabd1a1e46d9fb1e9a011c11e'
    assert sha(P)=='a04e7a7dde42f4d58359fbb3af130dde84089a5f891462b68e7732aae71a5fe9'
    assert sha(D/'T1315_ADMISSION.md')=='2b0f8293fb836bca3c144aa847a43bf132acfbaea17d66cadb1d7e0b5bb76e0b'
    verify({s[66:]:s[:64] for s in ack.read_text().splitlines()})
    pset={s[66:]:s[:64] for s in (PRE/'SHA256.txt').read_text().splitlines()}
    assert load(PRE/'LOCAL_READBACK.json')['status_after']==PRIOR
    reg=load(PRE/'REGISTRATION.json');ids=set(map(tuple,reg['retired']))
    for f in PRE.glob('*.json'):
        z=load(f)
        if 'pid' in z:ids.add((z['pid'],z['ticks']))
    retire(ids)
    pins={s:h for s,h in pset.items() if s.endswith(('.py','.mjb','.xml','.sh')) or (ROOT/s).parent==PRE}
    for s,h in load(R/'t1097_returns/REGISTRATION.json')['sources'].items():assert pins.setdefault(s,h)==h
    for f in [ack,PRE/'SHA256.txt',PRE/'LOCAL_READBACK.json',ACT,P,D/'T1315_ADMISSION.md',
              D/'T1091_MIN_REV1_PROTOCOL.md',D/'T1113_ACTOR_DECISION.md',D/'T1034_FACTOR_PROTOCOL.md',
              E/'t1034_trial.py',E/'t931_refresh.py',E/'t1313_zero.py',E/'t1091_r1_export_audit.py',
              E/'t1097_returns.py',E/'t1093_gru.py',R/'t1097_returns/FIELD_UNIT_MAP.json',
              R/'t1097_returns/REGISTRATION.json',ROOT/'run_stage.sh',*sorted(E.glob('t1315*.py'))]:
        assert pins.setdefault(rel(f),sha(f))==sha(f)
        if rel(f) in pset:assert sha(f)==pset[rel(f)]
    assert len(list(E.glob('t1315*.py')))==5
    verify(pins)
    return pins,sorted(ids)

def env_for(role,cpu):
    return dict(os.environ,STAGE_SERVICE_PID=str(os.getpid()),STAGE_PROCESS_CPU=str(cpu),
        T1315_REG=sha(O/'REGISTRATION.json'),PYOPENGL_PLATFORM='egl',MUJOCO_GL='egl',
        CUDA_VISIBLE_DEVICES=DEVICE if role in ('FIXTURE','MAIN_TRAIN','MAIN_EVAL','UPDATE') else '',
        LIBGL_ALWAYS_SOFTWARE='1',__EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/50_mesa.json',
        GALLIUM_DRIVER='llvmpipe',EGL_PLATFORM='surfaceless',LP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
        CUDA_CACHE_DISABLE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',TORCH_DEVICE_BACKEND_AUTOLOAD='0')

def launch_batch(role,reg,rh):
    cold=role.startswith('ZERO')
    workers=cold or role in ('TRAIN','TRAIN_AUDIT','EVAL','EVAL_AUDIT')
    folder=O/role if workers else O
    if workers:folder.mkdir()
    t0=time.monotonic()
    put(folder/('START.json' if workers else role+'_START.json'),dict(start=t0,registration=rh,**who()))
    ps=[];ids=[];pending=set()
    slots=[14] if cold or not workers else CPUS
    with contextlib.ExitStack() as stack:
        try:
            for i,cpu in enumerate(slots):
                f=stack.enter_context((folder/('%s_%02d.log'%(role,i))).open('xb'))
                arg=[str(E/'t1315_worker.py'),role,str(i)] if workers else [str(E/'t1315_compute.py'),role]
                p=subprocess.Popen(['taskset','-c',str(cpu),sys.executable,'-B',*arg],stdout=f,stderr=subprocess.STDOUT,
                                    env=env_for(role,cpu),cwd=ROOT)
                ps.append(p);ids.append([p.pid,ticks(p.pid)])
            put(folder/(role+'_PIDS.json'),dict(ids=ids,cpus=slots))
            count=0;pauses=0;last=0.
            while True:
                status=[p.poll() for p in ps]
                assert all(x is None or x==0 for x in status),(role,status)
                if all(x==0 for x in status):break
                now=time.monotonic()
                assert now-t0<899 and now-reg['start']<3590 and not (O/'STOP').exists()
                if now-last>.23:
                    last=now;count+=1
                    overlap=isolation.snapshot()['overlap']
                    for j,p in enumerate(ps):
                        if p.poll() is not None:continue
                        if overlap and j not in pending:
                            p.send_signal(signal.SIGSTOP);pending.add(j);pauses+=1
                        if not overlap and j in pending:
                            p.send_signal(signal.SIGCONT);pending.remove(j)
                    if count%40==0:
                        assert bytes_used(O)<2**31 and shutil.disk_usage(ROOT).free>40*2**30
                        assert int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])>3*2**20
                time.sleep(.04)
        except BaseException:
            for p in ps:
                if p.poll() is None:p.kill()
            for p in ps:p.wait()
            raise
    retire(ids)
    if workers:
        allrows={}
        for i,cpu in enumerate(slots):
            f=folder/('slot%02d'%i)
            w=load(f/'DONE.json')
            assert [w['pid'],w['ticks']]==ids[i] and w['cpu']==[cpu] and w['role']==role and w['reg']==rh
            assert sha(f/'PERSISTED.json')==w['persisted'] and allrows.keys().isdisjoint(w['data'])
            allrows.update(w['data'])
        if cold:
            assert set(allrows)==set(reg['cards']) and len(list(folder.rglob('RESET.json')))==24
            assert len(list(folder.rglob('QUERY.json')))==24
            if role=='ZERO_MAIN':
                prior=load(O/'ZERO_COLD'/'SEAL.json')['episodes']
                for name,r in allrows.items():
                    for k in ['state','frame','scene','limits','reset_goal_distance','factory_distance']:assert r[k]==prior[name][k]
                    compare(prior[name]['action'],r['action'],1e-7);compare(prior[name]['gap'],r['gap'],2e-8)
        else:
            tasks=jobs(role.split('_')[0])
            assert sorted(allrows)==sorted(k+'_'+a for k,a in tasks)
            assert sum(x['steps'] for x in allrows.values())<=CAP*len(tasks)
            if not role.endswith('AUDIT'):
                for v in allrows.values():verify(v['payload'])
                assert sum(x['queries'] for x in allrows.values())<=84*len(tasks)
        put(folder/'SEAL.json',dict(episodes=allrows,ids=ids,registration=rh,**who()))
    else:
        v=load(O/(role+'.json'));assert [v['pid'],v['ticks']]==ids[0] and v['role']==role
    put(O/(role+'_END.json'),dict(ids=ids,pauses=pauses,samples=count,elapsed=time.monotonic()-t0,**who()))
    print('SEALED',role,round(time.monotonic()-t0,2),'s',flush=True)

def totals():
    train=O/'TRAIN';test=O/'EVAL'
    def count(g):return dict(started=len(list(g.rglob('ATTEMPT.json'))),complete=len(list(g.rglob('TRACE.npz'))),
       steps=sum(p.stat().st_size for p in g.rglob('steps.u8')),queries=sum(p.stat().st_size for p in g.rglob('queries.u8')))
    return dict(train=count(train),evaluation=count(test),probe_resets=len(list(O.glob('ZERO_*/slot*/F*/RESET.json'))),
         probe_queries=len(list(O.glob('ZERO_*/slot*/F*/QUERY.json'))),optimizer_steps=len(list(O.glob('?_STEP.json'))),
         update_intents=len(list(O.glob('?_INTENT.json'))))

def main():
    with locked():
        start=time.monotonic();adm=health()
        assert not list(R.glob('t1315*')) and sha(S)==PRIOR
        pins,ids=inputs()
        reg=dict(task='T1315',prior_status=PRIOR,start=start,admission=adm,locks=list(map(rel,LOCKS)),
            max_bytes=2**31,total_sec=3600,stage_sec=900,retired=ids,pins=pins,cards=cards(),order=STAGES,
            jobs={k:jobs(k) for k in ['TRAIN','EVAL']},budget=dict(zero_resets=48,zero_queries=48,science=112,
            steps=940800,queries=9408,updates=2,automatic_extension=False),authorization='User scheme B, isolated pilot only',
            old_gate='NO-GO',base_digest=HASH,probe_eps=EPS,SGD_lr=ETA,**who())
        O.mkdir();put(O/'REGISTRATION.json',reg)
        rh=sha(O/'REGISTRATION.json')
        print('REGISTERED',rh,len(pins),len(ids),flush=True)
        phase='preflight';sealed={}
        try:
            assert net.digest(base())==HASH
            for phase in STAGES:
                assert sha(S)==PRIOR and sha(O/'REGISTRATION.json')==rh and not (O/'STOP').exists()
                assert bytes_used(O)<2**31 and time.monotonic()-start<3590
                verify(pins);verify(sealed)
                adm=health()
                put(O/(phase+'_ADMIT.json'),adm)
                if phase=='TRAIN':
                    assert load(O/'FIXTURE.json')['data']['synthetic']
                    assert (O/'ZERO_MAIN_END.json').exists() and (O/'ZERO_COLD_END.json').exists()
                    put(O/'ADMISSION.json',dict(approved=True,zero_updates=0,zero_steps=0,
                        prior=[sha(O/s) for s in ['ZERO_COLD/SEAL.json','ZERO_MAIN/SEAL.json','FIXTURE.json']],**who()))
                if phase=='EVAL':states('EVAL')
                launch_batch(phase,reg,rh)
                verify(sealed)
                sealed={rel(p):sha(p) for p in O.rglob('*') if p.is_file()}
            cnt=totals();assert cnt['optimizer_steps']==2 and cnt['probe_queries']==cnt['probe_resets']==48
            assert cnt['train']['complete']==64 and cnt['evaluation']['complete']==48
            verify(pins);verify(sealed)
            final=load(O/'MAIN_EVAL.json')['data']
            result=dict(status='PILOT_PASS_NO_PROMOTION' if final['passed'] else 'PILOT_FAIL_ROLLBACK',**final)
        except BaseException:
            put(O/'FAILURE.json',dict(phase=phase,trace=traceback.format_exc(),**who()))
            result=dict(status='STOP_ROLLBACK',failed_phase=phase,passed=False)
        assert net.digest(base())==HASH and sha(ACT)==pins[rel(ACT)]
        put(O/'RESULT.json',dict(**result,counts=totals(),active_model=HASH,discard_candidates=not result['passed'],
             old_gate='NO-GO',promoted=False,remote='NOT_VERIFIED',registration=rh,**who()))
        put(O/'CLOSEOUT.json',dict(result=sha(O/'RESULT.json'),usage=bytes_used(O),elapsed=time.monotonic()-start,**health()))
        print(result['status'],totals(),sha(O/'RESULT.json'),flush=True)
        if result['status']=='STOP_ROLLBACK':raise SystemExit(1)
if __name__=='__main__':main()
