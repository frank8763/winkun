"""T1312. Independent and CUDA interval certificates before any outcome access."""
from t1178_control import *
from t1240_response import compare
PRE=R/'t1311_failure_scope'
PROTO=D/'T1312_K6_INTERFACE.md'
PRIOR='f0e246b0c315a6d3f33ba67574204e6c0a0e6c241e913b27bdcdefccfcfa5edb'
def freeze():
    assert sha(PROTO)=='ddb0ab1e5581c8cdd89e84c6b903200dd6e517b6d2aee8e67ba1263f532348bf'
    ack=PRE/'RECEIPT.sha256'
    pins={rel(ack):'d1780a54372ef0147e8b717b80a779f60c7f3f26ddd2eee2675e2eea276eb831'}
    for f in (ack,PRE/'SHA256.txt'):
        assert sha(f)==pins[rel(f)]
        for line in f.read_text().splitlines():assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==6478
    reg=load(PRE/'REGISTRATION.json');ids=set(map(tuple,reg['retired']))
    for p in PRE.glob('*.json'):
        if p.name not in ('REGISTRATION.json','CLOSEOUT.json','LOCAL_READBACK.json') and not p.name.endswith(('_IDENTITY.json','_START.json')):continue
        w=load(p)
        if 'pid' in w:ids.add((w['pid'],w['ticks']))
    assert len(ids)==2739 and load(PRE/'LOCAL_READBACK.json')['status_after']==PRIOR
    extra=reg['source']['prefixes'];assert len(extra)==32
    for ep,file in extra.items():
        assert ep.endswith('-V0-B0') and file in pins
        p=(ROOT/file).with_name('DONE.json')
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    assert sum(bytes_used(p) for p in [PRE,R/'t1310_redundant_domain',R/'t1309_missing_windows',R/'t1308_k6_cover'])<=32*2**20
    old=R/'t1172_train_vertex/REGISTRATION.json'
    assert sha(old)=='96f588ee51d24c49a7be862a3db310448670cce8a06866e47830092a18ffff89'
    for p in [old,R/'t979_policy/fit/RESULT.json',D/'T1172_TRAIN_VERTEX_PROTOCOL.md',D/'T1097_RETURNS_PROTOCOL.md',R/'t1109_fork/split_manifest.json',E/'t1097_returns.py',E/'t1109_fork.py',E/'t1307_graph.py',D/'T1307_ACTION_GRAPH.md',D/'T1173_STRICT_W_PROTOCOL.md',D/'T1091_MIN_REV1_PROTOCOL.md',D/'T1113_ACTOR_DECISION.md',D/'T1144_SINGLE_PROTOCOL.md',D/'T1236_HANDOFF_FEASIBILITY.md']:
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    for f in ('t1312_adapter','t1312_windows','t1172_cold','t1172_collect','t1095_gate_v2','t1095_gate_cold_v2','t1091_r1_exporter','t1091_r1_cold','t1093_gru','t965_policy','t1310_mesh','t1310_lines','t1309_intervals','t1309_stress','t1308_cover','t1240_response','t1290_motion','t1165_compare','t1178_control'):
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
        if role in ('COLD_IO','MAIN_IO'):
            from t1312_adapter import prepare
            assert not (out/'SEAL_START.json').exists()
            data=prepare(out,role=='COLD_IO')
            finish(out,role,'K6_DRY_DISPATCH',data=data,labels_read=False)
        elif role=='SEAL':
            pp=[out/(s+'.json') for s in ('COLD_IO','MAIN_IO')]
            a,b=map(load,pp)
            assert a['wall_ns']<load(out/'MAIN_IO_START.json')['wall_ns'] and not (out/'INDEPENDENT_START.json').exists()
            assert not a['labels_read'] and not b['labels_read']
            st=compare(a['data'],b['data']);assert st['max_error']<=1e-10
            z=a['data']
            finish(out,role,'COMMANDS_SEALED',stats=st,slots=z['slots'],saturation=z['saturation'],starts=len(z['starts']),jobs=len(z['jobs']),
                offline_initial=64,files={rel(p):sha(p) for p in pp},labels_read=False)
        elif role in ('INDEPENDENT','MAIN'):
            from t1312_windows import verify_all
            finish(out,role,'SYNTHETIC_WINDOWS',findings=verify_all(out,role=='INDEPENDENT'))
        else:
            assert role=='RESULT'
            x,y=[load(out/(s+'.json')) for s in ('INDEPENDENT','MAIN')]
            assert x['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            a,b=x['findings'],y['findings']
            assert a['seal']==b['seal']==sha(out/'SEAL.json')
            stats=compare(a,b);assert stats['max_error']<1e-9
            g=load(out/'SEAL.json')
            assert g['jobs']==760 and len(a['negative'])==12 and a['count']['missing']==18 and a['count']['new_warning']==7
            assert g['starts']==32 and sum(g['slots'])==760 and max(g['slots'])==55
            finish(out,role,'STATIC_INTERFACE_ONLY',count=a['count'],negative=a['negative'],stats=stats,dispatch=g['stats'],starts=g['starts'],slots=g['slots'],
                   jobs=g['jobs'],clipped=g['saturation'],offline_initial=g['offline_initial'],native_resets=0,post_intervention_real_observations=0,
                   audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),parent=sha(PRE/'RESULT.json'),simulated=0,
                   real_support_unchanged=True,actor_authorized=False,physical_authorized=False)
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1312','t1312_k6_interface',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('COLD_IO','MAIN_IO','SEAL','INDEPENDENT','MAIN','RESULT')],
        dict(MiB=20,commands=0,fixed_proposals=760,workers_max=14,queries_offline=64,synthetic_per_route=128,
             negative_per_route=12,labels_before_seal=False,training_authorized=False,collection_authorized=False))
