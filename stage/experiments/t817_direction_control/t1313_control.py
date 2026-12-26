"""T1313. Single-use native initialization and proposal mapping protocol."""
from t1178_control import *
from t1240_response import compare
PRE=R/'t1312_k6_interface'
PROTO=D/'T1313_NATIVE_ZERO.md'
PRIOR='6ebf06291b5584866b11356bcdaeabbc45f50cb2a7d20615f8a6abce7c095307'
def freeze():
    assert sha(PROTO)=='263a2a1d0e82427a3e9ddcbe71bd67dcca585d9b772bc42fa73e31208e8b2a4b'
    ack=PRE/'RECEIPT.sha256'
    pins={rel(ack):'42bb11b6894d8d1bfa991d809b3f46c1fde6ea82d6956c7cb41a411f4bcb853c'}
    for f in (ack,PRE/'SHA256.txt'):
        assert sha(f)==pins[rel(f)]
        for line in f.read_text().splitlines():assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==6510
    reg=load(PRE/'REGISTRATION.json');ids=set(map(tuple,reg['retired']))
    for p in PRE.glob('*.json'):
        if p.name not in ('REGISTRATION.json','CLOSEOUT.json','LOCAL_READBACK.json') and not p.name.endswith(('_IDENTITY.json','_START.json')):continue
        w=load(p)
        if 'pid' in w:ids.add((w['pid'],w['ticks']))
    assert len(ids)==2747 and load(PRE/'LOCAL_READBACK.json')['status_after']==PRIOR
    extra=reg['source']['prefixes'];assert len(extra)==32
    for ep,file in extra.items():
        assert ep.endswith('-V0-B0') and file in pins
        p=(ROOT/file).with_name('DONE.json')
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    assert sum(bytes_used(p) for p in [PRE,R/'t1311_failure_scope',R/'t1310_redundant_domain',R/'t1309_missing_windows',R/'t1308_k6_cover'])<=32*2**20
    old=R/'t1172_train_vertex/REGISTRATION.json'
    assert sha(old)=='96f588ee51d24c49a7be862a3db310448670cce8a06866e47830092a18ffff89'
    for p in [old,R/'t979_policy/fit/RESULT.json',D/'T1172_TRAIN_VERTEX_PROTOCOL.md',D/'T1097_RETURNS_PROTOCOL.md',R/'t1109_fork/split_manifest.json',E/'t1097_returns.py',E/'t1109_fork.py',E/'t1307_graph.py',D/'T1307_ACTION_GRAPH.md',D/'T1173_STRICT_W_PROTOCOL.md',D/'T1091_MIN_REV1_PROTOCOL.md',D/'T1113_ACTOR_DECISION.md',D/'T1144_SINGLE_PROTOCOL.md',D/'T1236_HANDOFF_FEASIBILITY.md']:
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    native={s:h for s,h in load(old)['pins'].items() if s.endswith(('.py','.mjb','.sh','.xml'))}
    assert len(native)==131
    for s,h in native.items():assert pins.setdefault(s,h)==h
    for f in ('t1313_zero','t1096_cold','t1091_r1_export_audit','t1091_r1_native_export','t917_learn','t1312_adapter','t1312_windows','t1172_cold','t1172_collect','t1095_gate_v2','t1095_gate_cold_v2','t1091_r1_exporter','t1091_r1_cold','t1093_gru','t965_policy','t1310_mesh','t1310_lines','t1309_intervals','t1309_stress','t1308_cover','t1240_response','t1290_motion','t1165_compare','t1178_control'):
        p=E/(f+'.py');assert pins.setdefault(rel(p),sha(p))==sha(p)
    return pins,ids,dict(prefixes=extra,parent=rel(PRE))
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
            completed={};auxiliary={}
            for phase,file in routes:
                signal.alarm(0)
                assert not (out/'STOP').exists() and sha(S)==prior
                assert sha(out/'REGISTRATION.json')==rh
                admit()
                verify(pins)
                verify(completed);verify(auxiliary)
                before=admit()
                put(out/(phase+'_START.json'),dict(**before,registration=rh,code_sha256=sha(E/file)))
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=DEVICE if phase=='CHECK' else '',
                         CUBLAS_WORKSPACE_CONFIG=':4096:8',CUDA_CACHE_DISABLE='1',TORCH_DEVICE_BACKEND_AUTOLOAD='0',STAGE_EVIDENCE_DIR=str(out),
                         STAGE_REG_HASH=rh,STAGE_ROLE=phase)
                t=time.monotonic()
                if phase in ('INDEPENDENT','MAIN'):
                    env.update(STAGE_SERVICE_PID=str(os.getpid()),STAGE_PROCESS_CPU='14',NUMEXPR_NUM_THREADS='1',
                             PYOPENGL_PLATFORM='egl',MUJOCO_GL='egl',LIBGL_ALWAYS_SOFTWARE='1',
                             __EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/50_mesa.json',
                             EGL_PLATFORM='surfaceless',GALLIUM_DRIVER='llvmpipe',LP_NUM_THREADS='1')
                    log=out/(phase+'_NATIVE.log')
                    with log.open('xb') as stream:
                        subprocess.run([sys.executable,'-B',str(E/file)],env=env,check=True,timeout=150,
                                       stdout=stream,stderr=subprocess.STDOUT)
                    for member in [log,*(out/(phase+'_native')).rglob('*')]:
                        assert not member.is_symlink()
                        if member.is_file():auxiliary[rel(member)]=sha(member)
                    verify(auxiliary)
                else:
                    subprocess.run([sys.executable,'-B',str(E/file)],env=env,check=True,timeout=150)
                target=out/(phase+'.json')
                raw=load(target)
                retire([(raw['pid'],raw['ticks'])])
                assert raw['role']==phase and raw['registration']==rh and raw['cpu']==[14]
                assert all(raw[k]==v for k,v in BASE.items() if k!='live_policy_queries')
                assert raw['live_policy_queries']=={'INDEPENDENT':32,'MAIN':32,'CHECK':0,'RESULT':64}[phase]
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
            verify(completed);verify(auxiliary)
            assert sha(S)==prior and sha(out/'REGISTRATION.json')==rh
            put(out/'CLOSEOUT.json',dict(**{**BASE,'live_policy_queries':64},**health(),completed=completed,auxiliary=auxiliary,registration=rh,
                 attempts={k:1 for k,_ in routes},bytes_before_close=bytes_used(out)))
        except BaseException:
            put(out/('FAILURE_'+str(time.time_ns())+'.json'),dict(phase=phase,trace=traceback.format_exc(),**{**BASE,'live_policy_queries':None},**who()))
            raise
        finally:
            signal.alarm(0)


def seal_all(out,report,entry,expected,expected_result):
    signal.signal(signal.SIGALRM,timeout)
    signal.alarm(150)
    with locked():
        res=health()
        assert not list(out.glob('FAILURE*')) and not (out/'STOP').exists()
        assert not (out/'RECEIPT.sha256').exists()
        r=load(out/'REGISTRATION.json')
        c=load(out/'CLOSEOUT.json')
        assert c['registration']==sha(out/'REGISTRATION.json')==expected and sha(out/'RESULT.json')==expected_result
        assert sha(S)==r['prior_status']
        verify(r['pins'])
        verify(c['completed']);verify(c['auxiliary'])
        retire(r['retired']+[(r['pid'],r['ticks'])]+[(load(ROOT/p)['pid'],load(ROOT/p)['ticks']) for p in c['completed'] if p.endswith('.json')])
        old=S.read_bytes()
        put(out/'STATUS_ENTRY.md',entry)
        put(out/'REPORT.md',report)
        payload=sorted(set([p for p in out.rglob('*') if p.is_file()]+[ROOT/p for p in r['pins']]))
        ledger={rel(p):sha(p) for p in payload}
        put(out/'SHA256.txt',''.join(h+'  '+s+'\n' for s,h in ledger.items()))
        verify(ledger)
        tmp=S.with_name('.'+r['task']+'.status.pending')
        merged=entry.encode()+old
        assert bytes_used(out)+len(merged)+2**20 < r['max_bytes']
        assert sha(S)==r['prior_status'] and not tmp.exists()
        with tmp.open('xb') as f:
            f.write(merged)
            f.flush()
            os.fsync(f.fileno())
        assert tmp.read_bytes()==merged and S.read_bytes()==old
        os.replace(tmp,S)
        assert S.read_bytes()==merged
        put(out/'LOCAL_READBACK.json',dict(**{**BASE,'live_policy_queries':64},**res,items=len(ledger),all_sha256_equal=True,
            input_pins=len(r['pins']),status_before=r['prior_status'],status_after=sha(S),
            previous_status_exact_suffix=True,sha256_list=sha(out/'SHA256.txt'),result=expected_result))
        names=['SHA256.txt','LOCAL_READBACK.json']
        put(out/'RECEIPT.sha256',''.join(sha(out/n)+'  '+rel(out/n)+'\n' for n in names))
        for p in [out/'RECEIPT.sha256',out/'SHA256.txt']:
            verify({s[66:]:s[:64] for s in p.read_text().splitlines()})
        assert bytes_used(out)+len(merged)<r['max_bytes']
        print('SEALED',len(ledger),bytes_used(out),sha(out/'RECEIPT.sha256'),sha(S))
    signal.alarm(0)


def end(out,role,status,n,**data):
    assert not (out/'STOP').exists()
    put(out/(role+'.json'),dict(**{**BASE,'live_policy_queries':n},**who(),role=role,status=status,
        registration=os.environ['STAGE_REG_HASH'],resource_end=health(),labels_read=False,physics_steps=0,**data))

def work(role):
    out=start(role)
    try:
        if role in ('INDEPENDENT','MAIN'):
            from t1313_zero import inspect_start
            result=inspect_start(out,role)
            end(out,role,'ZERO_INTEGRATION',32,**result)
        elif role=='CHECK':
            from t1313_zero import cross
            end(out,role,'CUDA_COMMAND_CHECK',0,**cross(out))
        else:
            assert role=='RESULT'
            x,y,z=[load(out/(s+'.json')) for s in ('INDEPENDENT','MAIN','CHECK')]
            assert x['wall_ns']<load(out/'MAIN_START.json')['wall_ns']<y['wall_ns']<load(out/'CHECK_START.json')['wall_ns']<z['wall_ns']
            assert z['seals']=={k:sha(out/(k+'.json')) for k in ['INDEPENDENT','MAIN']}
            for v in [x,y]:
                assert v['native_resets']==v['live_policy_queries']==32 and v['step_attempts']==0
                assert v['physics_steps']==0 and not v['labels_read']
            assert (z['unique_histories'],z['sites'],z['proposals'],z['clipped'])==(32,253,760,0)
            assert all(z[k]['max_error']<=1e-10 for k in ('stats','controls'))
            end(out,role,'NATIVE_ZERO_ONLY',64,native_resets=64,starts=32,numpy_forward=32,torch_forward=32,
                independent_reconstruction=x['reconstruction'],by_route=z['stats'],actuator_reconstruction=z['controls'],
                center_error=z['center_error'],clipped=z['clipped'],proposal_count=z['proposals'],sites=z['sites'],
                route_hashes=z['seals'],gpu_receipt=sha(out/'CHECK.json'),parent=sha(PRE/'RESULT.json'),
                post_intervention_real_observations=0,real_support_unchanged=True,actor_authorized=False,physical_authorized=False)
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1313','t1313_native_zero',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('INDEPENDENT','MAIN','CHECK','RESULT')],
        dict(MiB=16,native_resets_max=64,initial_queries_max=64,fixed_proposals=760,workers_max=14,physics_steps_max=0,
             labels_read=False,training_authorized=False,collection_authorized=False))
