"""Sequential on-policy acquisition, independent optimizer replay, then deployment."""
from pathlib import Path
import importlib.util, fcntl, gzip, json, os, time, traceback, copy, hashlib
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t751_scientific_controller',HERE/'run.py')
C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
import t751_acquisition_native as RN
import t751_learning as L
A,N=C.A,C.M.N
torch,np,digest=A.torch,A.np,A.digest


def plan(name):
    p=dict(C.root_plan());child=C.read(C.OUT/name/'protocol.json')
    assert child['_root_sha256']==C.sha(C.OUT/'protocol.json');p.update(child);return p


def setup(name,hybrid=False):
    global RN
    if hybrid:
        import t751_hybrid_native as H
        import t751_tree_actor as Tree
        RN=H;loader=Tree.frozen
    else:loader=A.frozen
    RN.Base.G._real_affinity(0,{15});p=plan(name)
    N.OUT,N.DOC,N.HERE=C.OUT,C.DOC,C.HERE;N.verify=C.verify;N.worker=RN.worker
    N.A.frozen=loader;N.BASE_INSPECT=RN.inspect;N.setup(p);N.S.verify=C.verify;N.S.N.inspect=RN.inspect
    assert N.T.R.N.worker is RN.worker, 'Actual Pool must spawn this registered worker'
    from receive_guard import receive
    N.T.R.N.Pool.receive=receive
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);return p


def pool(rt):
    folder=Path(rt.p['out']);f=folder/'worker_generations.json';old=C.read(f) if f.exists() else []
    assert not old
    rt.pool=N.T.R.N.Pool(dict(rt.p,out=str(folder),native_stop_epoch=rt.deadline),rt.counts,rt.guard)


def event(role,phase='formal'):
    def emit(stage,index):
        assert time.time()<C.root_plan()['absolute_learning_stop']
        with (C.OUT/'fit_calls.jsonl').open('a') as f:
            f.write(json.dumps(dict(role=role,phase=phase,round=index,stage=stage,pid=os.getpid(),epoch=time.time()))+'\n')
    return emit


def rows(folder):
    return [json.loads(x) for x in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines()]


def descriptors(a):
    return {k:dict(dtype=v.dtype.str,shape=list(v.shape),nbytes=v.nbytes,
        bytes_sha256=hashlib.sha256(v.tobytes(order='C')).hexdigest()) for k,v in a.items()}


def compare_exact(a,b):
    assert set(a)==set(b)
    for k,v in a.items():
        other=b[k]
        assert v.dtype==other.dtype and v.shape==other.shape,(k,'typed shape')
        if v.dtype.kind in 'fc':assert np.isfinite(v).all() and np.isfinite(other).all()
        assert v.tobytes(order='C')==other.tobytes(order='C'),(k,'bitwise values')


def requests(rt,jobs,model,role,seeds):
    fresh=rt.request(jobs,model,role+'_fresh',True,seeds=seeds)
    references=[r for a,r in fresh]
    exact=rt.request(jobs,model,role+'_exact',False,references,seeds=seeds)
    for (a,r),(b,reference) in zip(exact,fresh):
        try:compare_exact(a,b)
        except BaseException:
            dest=Path(rt.p['out'])/'typed_comparison_failure.npz'
            if not dest.exists():N.T.R.E.N.write_npz(dest,N.T.R.E.N.S.packed(a),rt.p['full_bytes'])
            raise
        receipt=dict(exact_path=r['path'],reference_path=reference['path'],seed=r['seed'],
            job_id=r['job_id'],model_sha256=r['loaded_model_sha256'],array_digest=r['array_digest'],
            typed_arrays=descriptors(a),all_values_compared_bitwise=True,finite_float_arrays=True,
            native_interval_witness_vector_hash=digest(a['hold_sha256']),intervals=len(a['native_counts']),
            integration_sha256=r['integration_sha256'],new_independent_sample=False)
        with (Path(rt.p['out'])/'exact_receipts.jsonl').open('a') as f:f.write(json.dumps(receipt)+'\n')
    return fresh


def checkrows(p,folder):
    rr=rows(folder);by={r['path']:r for r in rr};assert len(by)==len(rr)
    receipts={r['exact_path']:r for r in [json.loads(x) for x in (folder/'exact_receipts.jsonl').read_text().splitlines()]}
    assert len(receipts)==sum(bool(r.get('exact')) for r in rr)
    for r in rr:
        C.verify(p);assert C.sha(r['path'])==r['sha256']
        assert C.sha(r['request']['model'])==r['loaded_model_sha256']
        if r.get('exact'):
            ref=by[r['reference_path']];a=RN.Base.C.E.N.S.arrays(ref['path']);receipt=receipts[r['path']]
            assert receipt['all_values_compared_bitwise'] and receipt['finite_float_arrays']
            assert receipt['typed_arrays']==descriptors(a)
            assert receipt['seed']==r['seed']==ref['seed'] and receipt['job_id']==r['job_id']==ref['job_id']
            assert receipt['model_sha256']==r['loaded_model_sha256']==ref['loaded_model_sha256']
            assert receipt['array_digest']==r['array_digest']==ref['array_digest']
            assert r['array_hashes']==ref['array_hashes'] and r['integration_sha256']==ref['integration_sha256']
            assert receipt['integration_sha256']==r['integration_sha256']
            assert receipt['native_interval_witness_vector_hash']==digest(a['hold_sha256'])
            compact=RN.Base.C.E.N.S.arrays(r['path'])
            assert set(compact)=={'actions','native_counts','end_flags'}
            for k,v in compact.items():assert np.array_equal(v,a[k])
        else:
            assert r['full'];a=RN.Base.C.E.N.S.arrays(r['path'])
        assert set(a)==set(r['array_hashes']) and all(digest(v)==r['array_hashes'][k] for k,v in a.items())
        RN.inspect(p,a,r)
    return rr


def preserve_failure_states(folder,p,objects,known):
    """Save changed actual optimizer states, deduplicating only verified equal states."""
    mapping={v['joint_hash']:v for v in known if v.get('joint_hash')}
    result={}
    for role,q,opt in objects:
        current=digest(L.state(q,opt))
        if not opt.state and q.phash()==p['initial_recovery']['policy_hash']:
            result[role]=dict(state_hash=current,unchanged_initial_fresh_optimizer=True);continue
        if current not in mapping:
            path=folder/f'failed_actual_{role}.pt.gz'
            mapping[current]=L.export(q,opt,p,path,0)
        result[role]=mapping[current]
    C.save(folder/'ACTUAL_FAILURE_STATES.json',result)


def fit(name):
    p=setup(name);folder=Path(p['out']);C.verify(p,force=True);N.T.R.E.L.install_stop_handlers()
    lock=(C.ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rt=N.S.NativeRuntime(p);q,ao=L.make(p);shadow,so=L.make(p);current=p['initial_recovery']
    entries=[];error=None;start=time.time();updates=0;fixed=L.fixed_hash(q)
    try:
        pool(rt)
        for index,seeds in enumerate(p['round_seeds']):
            assert time.time()<p['absolute_learning_stop'];C.verify(p,force=True)
            assert digest(L.state(q,ao))==digest(L.state(shadow,so))
            before=current
            value=requests(rt,p['jobs'],current,f'round{index:02d}',seeds)
            batches=[L.pack(q,a,r,lambda:C.verify(p)) for a,r in value]
            live=L.step(q,ao,p,batches,event('live'),index)
            twin=L.step(shadow,so,p,batches,event('shadow'),index)
            assert live==twin and digest(L.state(q,ao))==digest(L.state(shadow,so))
            assert L.fixed_hash(q)==fixed
            updates+=live['Actor']
            if live['Actor']:current=L.export(q,ao,p,folder/f'model_{index+1:02d}.pt.gz',updates)
            entries.append(dict(round=index,model_before=before,model_after=current,
                fresh_paths=[r['path'] for a,r in value],seeds=seeds,fit=live))
            C.save(folder/'rounds.json',entries)
            if live['state']=='NO_SIGNAL':break
        import t751_tree_actor as Tree
        manifest=C.read(C.ROOT/'stage/experiments/t749_terminal_option_contract/hybrid_model.json')
        manifest['recovery']=current
        path=folder/'final_hybrid_model.json';path.write_text(json.dumps(manifest,separators=(',',':'))+'\n')
        hybrid=Tree.frozen(p,path)
        description=dict(path=str(path),sha256=C.sha(path),bytes=path.stat().st_size,
            policy_hash=hybrid.phash(),joint_hash=digest(dict(normal=hybrid.normal.state_dict(),recovery=hybrid.recovery.state_dict())))
        assert hybrid.normal.phash()==manifest['normal']['policy_hash'] and hybrid.recovery.phash()==q.phash()
    except BaseException:
        error=traceback.format_exc();C.save(folder/'failure.json',dict(error=error,raw_preserved=True,no_restart=True))
        preserve_failure_states(folder,p,[('live',q,ao),('shadow',shadow,so)],
            [v['model_after'] for v in entries]+[current])
    finally:
        N.T.close(rt)
        C.save(folder/'summary.json',dict(state='FAILED' if error else 'COMPLETE',pid=os.getpid(),error=error,
            physics=sum(rt.counts),commands=rt.commands+7,rounds=entries,Actor=updates,Value=0,
            model=current,hybrid_model=locals().get('description'),fixed_hash=fixed,
            planned_rounds=16,unused_rounds=16-len(entries),stop_reason='NO_SIGNAL' if entries and entries[-1]['fit']['state']=='NO_SIGNAL' else 'FIXED_ROUND_LIMIT',
            pilot_samples_used_for_formal_updates=False,elapsed_seconds=time.time()-start))
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
    assert error is None,error


def fit_audit(name):
    p=setup(name);folder=Path(p['out']);C.verify(p,force=True);sm=C.read(folder/'summary.json')
    assert sm['state']=='COMPLETE' and not Path('/proc',str(sm['pid'])).exists()
    for g in C.read(folder/'worker_generations.json'):assert all(not Path('/proc',str(v)).exists() for v in [g['parent'],*g['workers']])
    assert time.time()<p['absolute_learning_stop']
    lock=(C.ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        rr=checkrows(p,folder);by={r['path']:r for r in rr};q,ao=L.make(p);updates=0
        for item in sm['rounds']:
            assert time.time()<p['absolute_learning_stop'];C.verify(p)
            assert q.phash()==item['model_before']['policy_hash']
            selected=[by[f] for f in item['fresh_paths']]
            assert [(v['job_id'],v['seed']) for v in selected]==[(j['id'],s) for j,s in zip(p['jobs'],p['round_seeds'][item['round']])]
            assert all(Path(v['path']).is_relative_to(folder/'episodes') for v in selected)
            batches=[L.pack(q,RN.Base.C.E.N.S.arrays(v['path']),v,lambda:C.verify(p)) for v in selected]
            result=L.step(q,ao,p,batches,event('independent'),item['round']);assert result==item['fit']
            updates+=result['Actor'];assert q.phash()==item['model_after']['policy_hash']
            if result['Actor']:
                saved=L.load(item['model_after']['path']);assert digest(L.state(q,ao))==saved['joint_hash']==item['model_after']['joint_hash']
        assert updates==sm['Actor'] and L.fixed_hash(q)==sm['fixed_hash']
        assert len(rr)==12*len(sm['rounds']) and sum(r['physics'] for r in rr)==sm['physics']<=p['max_physics']
        assert sm['commands']==len(rr)+14<=p['max_commands']
        calls=[json.loads(x) for x in (C.OUT/'fit_calls.jsonl').read_text().splitlines()]
        expected=[(v['round'],s) for v in sm['rounds'] if v['fit']['Actor'] for s in ['BEFORE','AFTER']]
        for role in ['live','shadow','independent']:assert [(v['round'],v['stage']) for v in calls if v['role']==role]==expected
        C.verify(p,force=True);C.save(folder/'audit.json',dict(state='PASS',rounds=len(sm['rounds']),Actor_each_role=updates,Value=0,
            full_fresh_causal_history_density_prefix_integrals_verified=True,exact_compact_receipts_all_typed_values_verified=True,
            all_live_shadow_independent_actor_optimizer_and_gradients_exact=True,pilot_not_used_for_formal_updates=True,
            new_native=0))
    except BaseException:
        C.save(folder/'audit_failure.json',dict(error=traceback.format_exc(),originals_preserved=True))
        if 'q' in locals():preserve_failure_states(folder,p,[('independent',q,ao)],[v['model_after'] for v in sm['rounds']])
        raise
    finally:fcntl.flock(lock,fcntl.LOCK_UN);lock.close()


def evaluate(name):
    p=setup(name,True);folder=Path(p['out']);C.verify(p,force=True);N.T.R.E.L.install_stop_handlers()
    assert C.read(C.OUT/'learn/audit.json')['state']=='PASS';model=p['evaluation_model']
    assert model==C.read(C.OUT/'learn/summary.json')['hybrid_model'] and C.sha(model['path'])==model['sha256']
    if model['policy_hash']==p['baseline_hybrid_policy_hash']:
        base=C.read(C.ROOT/'stage/runs/t749_terminal_option_contract/approach4/summary.json')
        assert base['model']['policy_hash']==model['policy_hash']
        C.save(folder/'summary.json',dict(state='COMPLETE',pid=os.getpid(),model=model,physics=0,commands=0,
            total=4,success=base['success'],success_ids=base['success_ids'],collision=len(base['collision_ids']),
            timeout=len(base['timeout_ids']),boundary=len(base['boundary_ids']),
            reused_identical_policy_no_native=True,reused_source=str(C.ROOT/'stage/runs/t749_terminal_option_contract/approach4')))
        return
    lock=(C.ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rt=N.S.NativeRuntime(p);error=None;value=[];start=time.time()
    try:pool(rt);value=requests(rt,p['jobs'],model,'deploy',[None]*len(p['jobs']))
    except BaseException:error=traceback.format_exc();C.save(folder/'failure.json',dict(error=error,raw_preserved=True,no_restart=True))
    finally:
        N.T.close(rt);fresh=[r for a,r in value]
        C.save(folder/'summary.json',dict(state='FAILED' if error else 'COMPLETE',pid=os.getpid(),error=error,model=model,
            physics=sum(rt.counts),commands=rt.commands+7,total=len(p['jobs']),success=sum(N.T.Prior.safe(r) for r in fresh),
            success_ids=[r['job_id'] for r in fresh if N.T.Prior.safe(r)],collision=sum(r['collision'] for r in fresh),
            timeout=sum(r['timeout'] for r in fresh),boundary=sum(r['field_boundary'] for r in fresh),elapsed_seconds=time.time()-start))
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
    assert error is None,error


def evaluate_audit(name):
    p=setup(name,True);folder=Path(p['out']);C.verify(p,force=True);sm=C.read(folder/'summary.json')
    assert sm['state']=='COMPLETE' and not Path('/proc',str(sm['pid'])).exists()
    if sm.get('reused_identical_policy_no_native'):
        original=Path(sm['reused_source']);assert C.read(original/'audit.json')['state']=='PASS'
        assert C.read(original/'summary.json')['model']['policy_hash']==sm['model']['policy_hash']==p['baseline_hybrid_policy_hash']
        assert sm['physics']==sm['commands']==0
        C.verify(p,force=True);C.save(folder/'audit.json',dict(state='PASS',reused_identical_policy=True,
            retained_complete_source_native_and_audit=str(original),new_native=0,new_learning=0))
        return
    for g in C.read(folder/'worker_generations.json'):assert all(not Path('/proc',str(v)).exists() for v in [g['parent'],*g['workers']])
    rr=checkrows(p,folder);fresh=[r for r in rr if not r.get('exact')]
    assert len(rr)==8 and len(fresh)==4 and {r['job_id'] for r in fresh}=={j['id'] for j in p['jobs']}
    assert sum(r['physics'] for r in rr)==sm['physics']<=p['max_physics'] and sm['commands']==22
    assert sorted(r['job_id'] for r in fresh if N.T.Prior.safe(r))==sorted(sm['success_ids'])
    C.verify(p,force=True);C.save(folder/'audit.json',dict(state='PASS',rows=8,
        complete_same_hybrid_dual_owncarry_tree_native_reward_prefix_exact=True,
        four_exact_compact_receipts_typed_bitwise_comparisons=True,new_native=0,new_learning=0))
