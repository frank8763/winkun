"""T1308. No label access, no action dispatch and no training."""
from t1178_control import *
from t1240_response import compare
PRE=R/'t1307a_graph_receipt'
PROTO=D/'T1308_K6_COVER.md'
PRIOR='1acf19683e68719582b8bfafd8e526619158ce80e3fb2884a84610d5d70a6e70'
def freeze():
    from t1308_cover import roster,SPL,M,U
    assert sha(PROTO)=='d14494a5165a439da56b6d0312ad20e0a89b8f7fbeae3515582047df2106218e'
    ack=PRE/'RECEIPT.sha256'
    pins={rel(ack):'05efae4f7ba46434a3be47a56af637ab15b21a23824d388c09746236ce02c376'}
    for f in (ack,PRE/'SHA256.txt'):
        assert sha(f)==pins[rel(f)]
        for line in f.read_text().splitlines():assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==6280
    reg=load(PRE/'REGISTRATION.json')
    ids=set(map(tuple,reg['retired']))
    for p in PRE.glob('*.json'):
        w=load(p)
        if 'pid' in w:ids.add((w['pid'],w['ticks']))
    assert len(ids)==2703 and load(PRE/'LOCAL_READBACK.json')['status_after']==PRIOR
    for p,h in [(SPL,'91872f7e396744b1bff5628e8e0af39281538061d420db5468e47d961bc70b39'),
                (M,'6e99e5b334f1b583d973c13f4ff5ebfbd0650f5d33825da55941c1a489f2f07a'),
                (U/'INDEPENDENT.json','653d6f20815cce897c320f2dea2bcaf007dcff80239471b1e96921fd09805c4c'),
                (U/'TRAIN.json','c602929d5e305930fa28c8016fd8f935ad30134bb58bf705ab21cf9d5c965a63')]:
        assert sha(p)==h==pins.setdefault(rel(p),h)
    prefixes={}
    for fam in roster():
        ep=fam+'-V0-B0'
        file,=(R/'t1097_returns/physical').glob('slot*/'+ep+'/decisions.jsonl')
        key=rel(file);prefixes[ep]=key
        assert pins.setdefault(key,sha(file))==sha(file)
    for f in ('t1308_cover','t1307_graph','t1290_motion','t1288_rays','t1240_response','t1165_compare','t1178_control'):
        p=E/(f+'.py')
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    return pins,ids,dict(prefixes=prefixes,registration_parent=rel(PRE))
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
        from t1308_cover import design,lines
        if role in ('INDEPENDENT','MAIN'):
            assert not (out/'SEAL_START.json').exists()
            if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            finish(out,role,'PROPOSED_COMMANDS_ONLY',design=design(out,role=='INDEPENDENT'),labels_read=False)
        elif role=='SEAL':
            pp=[out/(s+'.json') for s in ('INDEPENDENT','MAIN')]
            a,b=map(load,pp)
            assert not a['labels_read'] and not b['labels_read']
            stats=compare(a['design'],b['design']);assert stats['max_error']<=1e-12
            finish(out,role,'SEALED_BEFORE_LINES',stats=stats,files={rel(p):sha(p) for p in pp},labels_read=False)
        elif role in ('COLD_LINES','MAIN_LINES'):
            assert load(out/'SEAL.json')['wall_ns']<load(out/'COLD_LINES_START.json')['wall_ns']
            if role=='MAIN_LINES':assert load(out/'COLD_LINES.json')['wall_ns']<load(out/'MAIN_LINES_START.json')['wall_ns']
            finish(out,role,'NOMINAL_K6_DIAGNOSTIC',data=lines(out,role=='COLD_LINES'),labels_read=False)
        else:
            assert role=='RESULT'
            a,b=[load(out/(s+'.json'))['data'] for s in ('COLD_LINES','MAIN_LINES')]
            stats=compare(a,b);assert stats['max_error']<=1e-12
            z=load(out/'MAIN.json')['design'];g=load(out/'SEAL.json')
            sides=[dict(existing=len(t['existing']),missing=t['initial_missing'],planned=len(t['plan']),
                    unproven=t['holes'],peak=t['peak']) for t in z['sides']]
            coverage={tag:{k:v for k,v in d.items() if k!='rows'} for tag,d in a['tables'].items()}
            finish(out,role,'DESIGN_ONLY_NOT_REAL_SUPPORT',stats=stats,design_stats=g['stats'],budget=z['budget'],
                   q95=z['q95'],radius=z['radius'],sides=sides,candidates=z['candidates'],coverage=coverage,
                   prefix_missing=z['missing'],duplicates=z['duplicate'],inside=a['inside'],design=z['ready'],
                   hypothesis=a['hypothesis'],collect=False,labels_read=False,actor_authorized=False)
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1308','t1308_k6_cover',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('INDEPENDENT','MAIN','SEAL','COLD_LINES','MAIN_LINES','RESULT')],
        dict(MiB=48,commands=0,proposals_max=766,workers_max=14,labels=False,design_blocks=383,
             line_checks_per_route=1248,training_authorized=False,collection_authorized=False))
