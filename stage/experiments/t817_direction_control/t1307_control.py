"""T1307. Cross-family support and observed action graph. Scoring after double seal."""
from t1178_control import *
from t1240_response import compare,resource,M
PRE=R/'t1306_front_transport'
PROTO=D/'T1307_ACTION_GRAPH.md'
PRIOR='613cdb37f181c747c85cea56c94ab1ac349f0222610ba9b76ef733ca7f8102b0'
def freeze():
    assert sha(PROTO)=='28dacc57e0659ea214f7f5ecaa8d884b1eca7cbb076b5da2f9cb2d26e749eea0'
    ack=PRE/'RECEIPT.sha256'
    pins={rel(ack):'3c248abb8d1110f5bfc30491a5c5e1fb0b2d6cf0bed6e1fafc7246dd36f077b0'}
    for f in (ack,PRE/'SHA256.txt'):
        assert sha(f)==pins[rel(f)]
        for line in f.read_text().splitlines():assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==6235
    verify(pins)
    reg=load(PRE/'REGISTRATION.json')
    ids=set(map(tuple,reg['retired']))
    for p in PRE.glob('*.json'):
        w=load(p) if p.name not in ('INDEPENDENT.json','MAIN.json','RESULT.json','BOUNDARY.json','MAIN_BOUNDARY.json','CHECK_BOUNDARY.json','FORECAST.json','MAIN_FORECAST.json') else None
        if w and 'pid' in w:ids.add((w['pid'],w['ticks']))
    assert len(ids)==2690 and load(PRE/'LOCAL_READBACK.json')['status_after']==PRIOR
    src=reg['source'];assert len(src['tasks'])==672 and len(src['pairs'])==448
    assert all(f+'/ticks.jsonl.gz' in pins for k,f in src['tasks'].values())
    assert all(f+'/decisions.jsonl' in pins for k,f in src['tasks'].values())
    for p in [E/'t1307_graph.py',E/'t1307_score.py']:
        pins[rel(p)]=sha(p)
    for d,files in [('t1173_strict_w',['INDEPENDENT','TRAIN']),('t1236_handoff_feasibility',['COLD_SUPPORT','MAIN_SUPPORT','REGISTRATION','INDEPENDENT','MAIN','SEAL']),('t1252_scan_clock',['FORECAST','MAIN_FORECAST','SEAL'])]:
        for f in files:assert rel(R/d/(f+'.json')) in pins
    for f in ['t1240_response','t1165_compare','t1290_motion','t1288_rays','t1178_control']:assert rel(E/(f+'.py')) in pins
    return pins,ids,src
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
        from t1307_graph import forecast,fixture
        if role=='FIXTURE':
            finish(out,role,'GEOMETRY_SIX_CASES',examples=fixture())
        elif role in ('FORECAST','MAIN_FORECAST'):
            assert not (out/'INDEPENDENT_START.json').exists()
            if role=='MAIN_FORECAST':assert load(out/'FORECAST.json')['wall_ns']<load(out/'MAIN_FORECAST_START.json')['wall_ns']
            finish(out,role,'SEALED_INPUTS_ONLY',graph=forecast(out,role=='FORECAST'),labels_read=False)
        elif role=='SEAL':
            assert not (out/'INDEPENDENT_START.json').exists()
            paths=[out/(s+'.json') for s in ('FORECAST','MAIN_FORECAST')]
            a,b=map(load,paths)
            assert not a['labels_read'] and not b['labels_read']
            x,y=a['graph'],b['graph']
            check=compare(x,y)
            for k in ('official_extra','upper'):assert compare(x[k],y[k])['max_error']<=1.e-12
            finish(out,role,'GRAPH_DOUBLE_SEAL',files={rel(p):sha(p) for p in paths},stats=check,
                   n=len(x['edges']),labels_read=False)
        elif role in ('INDEPENDENT','MAIN'):
            seal0=load(out/'SEAL.json');verify(seal0['files'])
            assert not seal0['labels_read'] and seal0['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
            if role=='MAIN':assert load(out/'INDEPENDENT.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            from t1307_score import score
            finish(out,role,'OFFLINE_COMPARISONS',findings=score(out,role=='INDEPENDENT'),seal=sha(out/'SEAL.json'))
        else:
            assert role=='RESULT'
            a,b=[load(out/(tag+'.json')) for tag in ('INDEPENDENT','MAIN')]
            assert a['seal']==b['seal']==sha(out/'SEAL.json')
            x,y=a['findings'],b['findings']
            chk=compare(x,y);ge=compare(x['geometry'],y['geometry']);assert ge['max_error']<=1e-12
            s=y['summary'];reg=s['registered']
            assert reg['n']==448 and s['k6']['n']==416 and reg['official_line']==32 and s['k6']['official_line']==0
            assert reg['safer_right']==10 and reg['safer_left']==5 and reg['estimable']==404
            assert reg['gain_estimable']==9 and reg['protect_estimable']==4
            assert reg['conflict_est']==46 and reg['ordered_est']==58
            for key,rec in y['rows'].items():
                if rec['original']:continue
                if rec['flags']['official_direct']:
                    assert y['rows'][rec['anchor_key']]['flags']['official_aligned']
            finish(out,role,'OFFLINE_ACTION_GRAPH_ONLY',summary=s,stats=chk,geometry_check=ge,
                 audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'),witness=x['witness'],
                 seal=a['seal'],actor_authorized=False)
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1307','t1307_action_graph',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('FIXTURE','FORECAST','MAIN_FORECAST','SEAL','INDEPENDENT','MAIN','RESULT')],
        dict(MiB=128,synthetic=6,original=448,arms=672,extra_cap=1024,geometry_cap=4416,workers_max=14,
             max_decoded_logs=0,labels_before_seal=False,training_authorized=False,fitted_models=0))
