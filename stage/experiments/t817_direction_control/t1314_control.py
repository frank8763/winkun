"""T1314. Recovery bound only. No native initialization, scoring, policy or simulator."""
from t1178_control import *
from t1240_response import compare
PRE=R/'t1313_native_zero'
PROTO=D/'T1314_RECEIPT_BOUND.md'
PRIOR='5d09329345686c0baa03ff3dce504956dca2f17c1d96fd08874b8ff530781fb2'
def freeze():
    assert sha(PROTO)=='e20a2152d1ddb5aa9589d9e516049c5c16b0c83eb5844a483482a068f543b3a3'
    ack=PRE/'RECEIPT.sha256'
    pins={rel(ack):'dab4b5ee97c3327819773bb972ffe322f84f207ba2daadb2726fa505fec78b71'}
    for f in (ack,PRE/'SHA256.txt'):
        assert sha(f)==pins[rel(f)]
        for line in f.read_text().splitlines():assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==6551
    reg=load(PRE/'REGISTRATION.json');ids=set(map(tuple,reg['retired']))
    for p in PRE.glob('*.json'):
        if not p.is_file():continue
        w=load(p)
        if 'pid' in w:ids.add((w['pid'],w['ticks']))
    assert len(ids)==2752 and load(PRE/'LOCAL_READBACK.json')['status_after']==PRIOR
    extra=reg['source']['prefixes'];assert len(extra)==32
    assert sum(bytes_used(p) for p in [PRE,R/'t1312_k6_interface',R/'t1311_failure_scope',R/'t1310_redundant_domain',R/'t1309_missing_windows',R/'t1308_k6_cover'])<=34*2**20
    for p in (E/'t1314_bound.py',E/'t1313_zero.py',E/'t1313_control.py',E/'t1091_r1_native_export.py',
              D/'T1313_NATIVE_ZERO.md',D/'T1313_EXIT_NOTE.md',E/'t1290_motion.py',E/'t1288_rays.py',
              E/'t1240_response.py',E/'t1165_compare.py',E/'t1178_control.py'):
        assert pins.setdefault(rel(p),sha(p))==sha(p)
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
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=DEVICE if phase=='MAIN_BOUND' else '',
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
        if role in ('COLD_BOUND','MAIN_BOUND'):
            from t1314_bound import cold_bound,main_bound
            assert not (out/'SEAL_START.json').exists()
            value=(cold_bound if role=='COLD_BOUND' else main_bound)(out)
            finish(out,role,'CAPACITY_ONLY',bound=value,labels_read=False)
        elif role=='SEAL':
            paths=[out/(t+'.json') for t in ('COLD_BOUND','MAIN_BOUND')]
            x,y=map(load,paths)
            assert x['wall_ns']<load(out/'MAIN_BOUND_START.json')['wall_ns'] and not (out/'INDEPENDENT_START.json').exists()
            assert x['bound']==y['bound'] and not x['labels_read'] and not y['labels_read']
            b=x['bound']
            assert len(b['families'])==32 and b['sites']==253
            assert len(b['table'])==561 and sum(row[5] for row in b['table'])==3**32
            assert sum(r[2] for r in b['families'])==760
            finish(out,role,'BOUND_SEALED',stats=compare(x['bound'],y['bound']),files={rel(k):sha(k) for k in paths},labels_read=False)
        elif role in ('INDEPENDENT','MAIN'):
            from t1314_bound import cold_evidence,main_evidence
            verify(load(out/'SEAL.json')['files'])
            value=(cold_evidence if role=='INDEPENDENT' else main_evidence)(out)
            finish(out,role,'SOURCE_AND_WITNESS',evidence=value,seal=sha(out/'SEAL.json'),labels_read=False)
        else:
            assert role=='RESULT'
            x,y=[load(out/(t+'.json')) for t in ('INDEPENDENT','MAIN')]
            assert x['wall_ns']<load(out/'MAIN_START.json')['wall_ns'] and x['seal']==y['seal']==sha(out/'SEAL.json')
            assert x['evidence']==y['evidence']
            a=x['evidence'];stats=compare(a,y['evidence'])
            b=load(out/'COLD_BOUND.json')['bound']
            assert a['dirs']==[f[0] for f in b['families']] and a['tags']==32
            assert not any(a['records']) and a['capacity']==[64,64] and a['charged']==32
            assert a['missing_state']==['qacc_warmstart'] and a['toy'][2:]==[True,True,False,True]
            rem=min(a['capacity'])-a['charged']
            rows=[r for r in b['table'] if r[2]<=rem]
            maxpaired=max(r[0] for r in rows)
            dual=next(r for r in rows if r[:2]==[maxpaired,0])
            all32=[r for r in rows if sum(r[:2])==32]
            assert len(all32)==1 and all32[0][0]==0 and maxpaired==16
            assert max(r[4] for r in rows)==dual[4]<760
            full=next(r for r in b['table'] if r[:2]==[32,0])
            assert full==[32,0,64,760,760,1]
            finish(out,role,'BLOCKED_NO_EQUIVALENT_RECOVERY',stats=stats,bound_stats=load(out/'SEAL.json')['stats'],
                 combinations=3**32,states=len(b['table']),distribution=sorted([f[2] for f in b['families']]),
                 remaining=rem,if_all_families_visited=all32[0],best_paired_relaxed=dual,required=full,
                 min_extra_each=full[2]-rem,cumulative_min=full[2]+a['charged'],original_proofs_accepted=0,
                 sealed_pairs_now=0,fields_not_in_frame=a['unshared'],lost=a['missing_state'],toy=a['toy'],
                 manual_repeat_authorization_needed=True,labels_read=False,native_resets=0,unused=rem,physical_authorized=False,
                 actor_authorized=False,real_support_unchanged=True,independent=sha(out/'INDEPENDENT.json'),
                 primary=sha(out/'MAIN.json'),parent=a['receipt'])
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1314','t1314_receipt_bound',PROTO,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('COLD_BOUND','MAIN_BOUND','SEAL','INDEPENDENT','MAIN','RESULT')],
        dict(MiB=12,native_resets=0,simulated_steps=0,policy_queries=0,workers_max=14,fixed_proposals=760,
             histories=32,capacity_states=561,evidence_witnesses=1,labels_read=False,training_authorized=False,collection_authorized=False))
