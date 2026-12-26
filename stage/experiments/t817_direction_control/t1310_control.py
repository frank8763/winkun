"""T1310. Independent and CUDA interval certificates before any outcome access."""
from t1178_control import *
from t1240_response import compare
PRE=R/'t1309_missing_windows'
PROTO=D/'T1310_REDUNDANT_DOMAIN.md'
PRIOR='00ccd824374b3bdcde26ee8c1ae36d8f5cccfac4aff594eb17adedcb99199216'
def freeze():
    assert sha(PROTO)=='4ca19d08bd425d3369c06ad4efce1cfd0f676f46ba17f25c786e310c1da20877'
    ack=PRE/'RECEIPT.sha256'
    pins={rel(ack):'1d1030e6637ad9eed9829dcc76eb3ed7d284719bad4e619564644811a0e28d85'}
    for f in (ack,PRE/'SHA256.txt'):
        assert sha(f)==pins[rel(f)]
        for line in f.read_text().splitlines():assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==6408
    reg=load(PRE/'REGISTRATION.json');ids=set(map(tuple,reg['retired']))
    for p in PRE.glob('*.json'):
        if p.name not in ('REGISTRATION.json','CLOSEOUT.json','LOCAL_READBACK.json') and not p.name.endswith(('_IDENTITY.json','_START.json')):continue
        w=load(p)
        if 'pid' in w:ids.add((w['pid'],w['ticks']))
    assert len(ids)==2720 and load(PRE/'LOCAL_READBACK.json')['status_after']==PRIOR
    extra=reg['source']['prefixes'];assert len(extra)==32
    for ep,file in extra.items():
        assert ep.endswith('-V0-B0') and file in pins
        p=(ROOT/file).with_name('DONE.json')
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    assert max(bytes_used(p) for p in [PRE,R/'t1308_k6_cover'])<=8*2**20
    for f in ('t1310_mesh','t1310_lines','t1309_intervals','t1309_stress','t1308_cover','t1240_response','t1290_motion','t1165_compare','t1178_control'):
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
        from t1310_lines import atlas,pack,unpack,fixture,audit
        if role in ('INDEPENDENT','MAIN'):
            from t1310_mesh import design
            cold=role=='INDEPENDENT'
            if not cold:assert load(out/'INDEPENDENT_IDENTITY.json')['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
            assert not (out/'SEAL_START.json').exists()
            tests=fixture() if cold else None
            design0=design(out,cold)
            finish(out,role,'GLOBAL_PROPOSAL',design=design0,tests=tests,labels_read=False,paths_read=False)
        elif role=='SEAL':
            pp=[out/(s+'.json') for s in ('INDEPENDENT','MAIN')]
            a,b=map(load,pp)
            assert all(not z['paths_read'] and not z['labels_read'] for z in (a,b))
            assert a['wall_ns']<load(out/'MAIN_START.json')['wall_ns'] and not (out/'COLD_LINES_START.json').exists()
            stats=compare(a['design'],b['design']);assert stats['max_error']<=1e-12
            finish(out,role,'DESIGN_SEALED',stats=stats,summary=a['design']['summary'],files={rel(p):sha(p) for p in pp},labels_read=False)
        elif role in ('COLD_LINES','MAIN_LINES'):
            assert not (out/'CHECK_START.json').exists()
            view=atlas(out,role=='COLD_LINES')
            finish(out,role,'LINE_GEOMETRY',intervals=pack(view),cells=sum(len(v[1]) for v in view['lines'].values()),labels_read=False)
        elif role=='CHECK':
            pp=[out/(s+'.json') for s in ('COLD_LINES','MAIN_LINES')]
            a,b=map(load,pp)
            assert not a['labels_read'] and not b['labels_read'] and a['cells']==b['cells']
            assert a['wall_ns']<load(out/'MAIN_LINES_START.json')['wall_ns'] and not (out/'COLD_EVAL_START.json').exists()
            one,two=unpack(a['intervals']),unpack(b['intervals'])
            stats=compare(one,two);assert stats['max_error']<=1e-12
            assert len(one['lines'])==416
            finish(out,role,'LINES_SEALED',stats=stats,cells=a['cells'],coords=one['coordinates'],design=sha(out/'SEAL.json'),files={rel(p):sha(p) for p in pp},labels_read=False)
        elif role in ('COLD_EVAL','MAIN_EVAL'):
            finish(out,role,'HISTORICAL_GROUPS',findings=audit(out,role=='COLD_EVAL'))
        else:
            assert role=='RESULT'
            x,y=[load(out/(s+'.json')) for s in ('COLD_EVAL','MAIN_EVAL')]
            assert x['wall_ns']<load(out/'MAIN_EVAL_START.json')['wall_ns']
            a,b=x['findings'],y['findings']
            assert a['seal']==b['seal']==sha(out/'CHECK.json')
            stats=compare(a,b);assert stats['max_error']<=1e-12
            g=load(out/'CHECK.json');d=load(out/'SEAL.json');s=a['summary']
            assert [s[k]['n'] for k in ('all','protect','gain','focus')]==[416,4,9,13]
            assert len(a['rows'])==416
            ok=d['summary']['ready'] and all(t['n']==t['combined_two']==t['inside']==t['both_mirrors_nominal']==t['new_two']==t['endpoint_two'] for t in s.values())
            finish(out,role,'CONDITIONAL_GEOMETRY_ONLY',summary=s,design=d['summary'],stats=stats,geometry=g['stats'],mesh=d['stats'],cells=g['cells'],coords=g['coords'],
                focus={k:a['rows'][k] for k in a['groups']['focus']},counts={k:len(v) for k,v in a['context'].items()},conditional_pass=ok,
                registration_parent=sha(PRE/'REGISTRATION.json'),audit=sha(out/'COLD_EVAL.json'),primary=sha(out/'MAIN_EVAL.json'),
                simulated=0,real_support_unchanged=True,actor_authorized=False)
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1310','t1310_redundant_domain',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('INDEPENDENT','MAIN','SEAL','COLD_LINES','MAIN_LINES','CHECK','COLD_EVAL','MAIN_EVAL','RESULT')],
        dict(MiB=32,commands=0,proposals=760,workers_max=14,lines=416,sites_max=253,coordinates_max=1294,
             pair_scenarios=288420,labels_before_seal=False,training_authorized=False,collection_authorized=False))
