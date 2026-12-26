"""T1311. Independent and CUDA interval certificates before any outcome access."""
from t1178_control import *
from t1240_response import compare
PRE=R/'t1310_redundant_domain'
PROTO=D/'T1311_FAILURE_SCOPE.md'
PRIOR='486c48c937ce8b77d6a07c834195e9d9b6b58b60d116c42bdc251b36a950b572'
def freeze():
    assert sha(PROTO)=='5074ac132887489402d47be7cc6b14b1c10ca3d39e6611f474240c96f1eb251d'
    ack=PRE/'RECEIPT.sha256'
    pins={rel(ack):'7dc493334165285605efa4c526cdf37b0ef8bc0bf5034000bdd12912b5551348'}
    for f in (ack,PRE/'SHA256.txt'):
        assert sha(f)==pins[rel(f)]
        for line in f.read_text().splitlines():assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==6446
    reg=load(PRE/'REGISTRATION.json');ids=set(map(tuple,reg['retired']))
    for p in PRE.glob('*.json'):
        if p.name not in ('REGISTRATION.json','CLOSEOUT.json','LOCAL_READBACK.json') and not p.name.endswith(('_IDENTITY.json','_START.json')):continue
        w=load(p)
        if 'pid' in w:ids.add((w['pid'],w['ticks']))
    assert len(ids)==2731 and load(PRE/'LOCAL_READBACK.json')['status_after']==PRIOR
    extra=reg['source']['prefixes'];assert len(extra)==32
    for ep,file in extra.items():
        assert ep.endswith('-V0-B0') and file in pins
        p=(ROOT/file).with_name('DONE.json')
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    assert sum(bytes_used(p) for p in [PRE,R/'t1309_missing_windows',R/'t1308_k6_cover'])<=32*2**20
    for p in [R/'t1109_fork/split_manifest.json',E/'t1097_returns.py',E/'t1109_fork.py',E/'t1307_graph.py',D/'T1307_ACTION_GRAPH.md',D/'T1173_STRICT_W_PROTOCOL.md',D/'T1091_MIN_REV1_PROTOCOL.md',D/'T1113_ACTOR_DECISION.md',D/'T1144_SINGLE_PROTOCOL.md',D/'T1236_HANDOFF_FEASIBILITY.md']:
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    for f in ('t1311_geo','t1311_eval','t1310_mesh','t1310_lines','t1309_intervals','t1309_stress','t1308_cover','t1240_response','t1290_motion','t1165_compare','t1178_control'):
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
        assert not list(R.glob(name.lower()+'*')) and list(D.glob(name+'*FAIL*'))==[PROTO]
        assert sha(S)==prior
        phase='registration'
        out.mkdir()
        try:
            pins,ids,extra=freeze()
            for p in [protocol,E/'t1311_control.py',D/'T1311A_INTAKE.md',Path(__file__).resolve(),E.parent/'retention_memory/resource_isolation.py',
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
        from t1311_geo import geometry,pack,unpack
        if role in ('COLD_GEO','MAIN_GEO'):
            assert not (out/'SEAL_START.json').exists()
            data=geometry(out,role=='COLD_GEO')
            finish(out,role,'FIXED_SITE_CERTIFICATES',compressed=pack(data),lower=data['lower'],identities=data['identities'],labels_read=False)
        elif role=='SEAL':
            pp=[out/(s+'.json') for s in ('COLD_GEO','MAIN_GEO')]
            a,b=map(load,pp)
            assert a['wall_ns']<load(out/'MAIN_GEO_START.json')['wall_ns'] and not (out/'INDEPENDENT_START.json').exists()
            assert not a['labels_read'] and not b['labels_read']
            stats=compare(unpack(a['compressed']),unpack(b['compressed']))
            assert stats['max_error']<=1e-12
            finish(out,role,'SEALED_BEFORE_GROUPS',stats=stats,lower=a['lower'],identities=a['identities'],files={rel(p):sha(p) for p in pp},labels_read=False)
        elif role in ('INDEPENDENT','MAIN'):
            from t1311_eval import score
            finish(out,role,'COMMON_MISSING_CASES',findings=score(out,role=='INDEPENDENT'))
        else:
            assert role=='RESULT'
            x,y=[load(out/(s+'.json')) for s in ('INDEPENDENT','MAIN')]
            assert x['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            a,b=x['findings'],y['findings']
            assert a['seal']==b['seal']==sha(out/'SEAL.json')
            stats=compare(a,b);assert stats['max_error']<=1e-12
            g=load(out/'SEAL.json')
            assert [len(a['groups'][k]) for k in ('all','protect','gain','focus')]==[416,4,9,13]
            finish(out,role,'STRESS_ONLY_NO_ACTOR',summary=a['summary'],lower=g['lower'],stats=stats,geometry=g['stats'],identities=g['identities'],
                   counts={k:len(v) for k,v in a['context'].items()},audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),
                   parent=sha(PRE/'RESULT.json'),simulated=0,real_support_unchanged=True,actor_authorized=False)
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1311','t1311_failure_scope',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('COLD_GEO','MAIN_GEO','SEAL','INDEPENDENT','MAIN','RESULT')],
        dict(MiB=24,commands=0,fixed_proposals=760,workers_max=14,lines=416,sites=253,coordinates=1294,
             compound_upper=32*288420,labels_before_seal=False,training_authorized=False,collection_authorized=False))
