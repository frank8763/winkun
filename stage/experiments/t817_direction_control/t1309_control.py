"""T1309. Independent and CUDA interval certificates before any outcome access."""
from t1178_control import *
from t1240_response import compare
PRE=R/'t1308_k6_cover'
PROTO=D/'T1309_MISSING_WINDOWS.md'
PRIOR='0819d3931d528376e1e9a8507a26d9aff78f22ace407d27ac0edd331c526b8af'
def freeze():
    assert sha(PROTO)=='480e43387963067c1e0a15e70f6bba4d411dd7bbb91239c45ed8ccffd7d4a796'
    ack=PRE/'RECEIPT.sha256'
    pins={rel(ack):'4328c1bc5731f120caef76f2a97fcc99de213c65bccfb1829f66c0f427eb15c5'}
    for f in (ack,PRE/'SHA256.txt'):
        assert sha(f)==pins[rel(f)]
        for line in f.read_text().splitlines():assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==6344
    reg=load(PRE/'REGISTRATION.json');ids=set(map(tuple,reg['retired']))
    for p in PRE.glob('*.json'):
        w=load(p)
        if 'pid' in w:ids.add((w['pid'],w['ticks']))
    assert len(ids)==2711 and load(PRE/'LOCAL_READBACK.json')['status_after']==PRIOR
    extra=reg['source']['prefixes'];assert len(extra)==32
    for ep,file in extra.items():
        assert ep.endswith('-V0-B0') and file in pins
        p=(ROOT/file).with_name('DONE.json')
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    for f in ('t1309_intervals','t1309_stress','t1308_cover','t1240_response','t1290_motion','t1165_compare','t1178_control'):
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
        from t1309_intervals import atlas,pack,unpack,fixture
        if role=='FIXTURE':
            finish(out,role,'BOUNDARIES',tests=fixture(),labels_read=False)
        elif role in ('COLD_ATLAS','MAIN_ATLAS'):
            assert not (out/'SEAL_START.json').exists() and not (out/'INDEPENDENT_START.json').exists()
            if role=='MAIN_ATLAS':assert load(out/'COLD_ATLAS.json')['wall_ns']<load(out/'MAIN_ATLAS_START.json')['wall_ns']
            view=atlas(out,role=='COLD_ATLAS')
            finish(out,role,'MISSING_WINDOWS_ATLAS',intervals=pack(view),cells=sum(len(v[1]) for v in view['lines'].values()),labels_read=False)
        elif role=='SEAL':
            assert not (out/'INDEPENDENT_START.json').exists()
            pp=[out/(s+'.json') for s in ('COLD_ATLAS','MAIN_ATLAS')]
            a,b=map(load,pp)
            assert not a['labels_read'] and not b['labels_read'] and a['cells']==b['cells']
            one,two=unpack(a['intervals']),unpack(b['intervals'])
            stats=compare(one,two);assert stats['max_error']<=1e-12
            assert len(one['lines'])==416
            finish(out,role,'SEALED_GEOMETRY',stats=stats,cells=a['cells'],files={rel(p):sha(p) for p in pp},labels_read=False)
        elif role in ('INDEPENDENT','MAIN'):
            from t1309_stress import stress
            if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            finish(out,role,'HISTORICAL_STRESS',findings=stress(out,role=='INDEPENDENT'))
        else:
            assert role=='RESULT'
            a,b=[load(out/(s+'.json'))['findings'] for s in ('INDEPENDENT','MAIN')]
            assert a['seal']==b['seal']==sha(out/'SEAL.json')
            for obj in [a,b]:obj['incidence']=unpack(obj['incidence'])
            stats=compare(a,b);assert stats['max_error']<=1e-12
            g=load(out/'SEAL.json');s=a['summary']
            assert [s[k]['n'] for k in ('all','protect','gain','focus')]==[416,4,9,13]
            assert set(a['incidence'])==set(unpack(load(out/'COLD_ATLAS.json')['intervals'])['lines'])
            finish(out,role,'COUNTERFACTUAL_DELETIONS_ONLY',summary=s,groups=a['groups'],short=a['short'],
                stress_missing=a['stress_missing'],assigned=a['assigned'],stats=stats,geometry=g['stats'],cells=g['cells'],
                counts={k:len(v) for k,v in a['context'].items()},robust=s['all']['two_guarantee'],
                registration_parent=sha(PRE/'REGISTRATION.json'),audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),
                simulated=0,real_support_unchanged=True,actor_authorized=False)
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1309','t1309_missing_windows',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('FIXTURE','COLD_ATLAS','MAIN_ATLAS','SEAL','INDEPENDENT','MAIN','RESULT')],
        dict(MiB=16,commands=0,proposals=760,workers_max=14,lines=416,owners=1801,coordinates=1420,
             pair_scenarios=288420,labels_before_seal=False,training_authorized=False,collection_authorized=False))
