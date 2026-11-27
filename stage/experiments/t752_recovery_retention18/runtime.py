from pathlib import Path
import importlib.util,fcntl,gzip,json,time,os,traceback,hashlib
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t752_runtime_controller',HERE/'run.py');C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
import t752_hybrid_native as RN
import t752_tree_actor as Tree
A,N=C.A,C.M.N
torch,np,digest=A.torch,A.np,A.digest

def setup(name):
    RN.Base.G._real_affinity(0,set(range(8,16)));p=dict(C.root_plan());child=C.read(C.OUT/name/'protocol.json')
    assert child['_root_sha256']==C.sha(C.OUT/'protocol.json');p.update(child)
    N.OUT,N.DOC,N.HERE=C.OUT,C.DOC,C.HERE;N.verify=C.verify;N.worker=RN.worker;N.A.frozen=Tree.frozen;N.BASE_INSPECT=RN.inspect
    N.setup(p);N.S.verify=C.verify;N.S.N.inspect=RN.inspect
    from receive_guard import receive
    N.T.R.N.Pool.receive=receive
    assert N.T.R.N.worker is RN.worker
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);return p


def pool(rt):
    folder=Path(rt.p['out']);f=folder/'worker_generations.json';old=C.read(f) if f.exists() else []
    assert not old
    rt.pool=N.T.R.N.Pool(dict(rt.p,out=str(folder),native_stop_epoch=rt.deadline),rt.counts,rt.guard)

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

def evaluate(name):
    p=setup(name);folder=Path(p['out']);C.verify(p,force=True);N.T.R.E.L.install_stop_handlers();model=p['evaluation_model']
    assert C.sha(model['path'])==model['sha256'] and Tree.frozen(p,model['path']).phash()==model['policy_hash']
    lock=(C.ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rt=N.S.NativeRuntime(p);error=None;value=[];start=time.time()
    try:pool(rt);value=requests(rt,p['jobs'],model,'rest14',[None]*len(p['jobs']))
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
    p=setup(name);folder=Path(p['out']);C.verify(p,force=True);sm=C.read(folder/'summary.json')
    assert sm['state']=='COMPLETE' and not Path('/proc',str(sm['pid'])).exists()
    for g in C.read(folder/'worker_generations.json'):assert all(not Path('/proc',str(v)).exists() for v in [g['parent'],*g['workers']])
    rr=checkrows(p,folder);fresh=[r for r in rr if not r.get('exact')]
    assert len(rr)==28 and len(fresh)==14 and [r['job_id'] for r in fresh]==[j['id'] for j in p['jobs']]
    assert sum(r['physics'] for r in rr)==sm['physics']<=p['max_physics'] and sm['commands']==42
    assert sorted(r['job_id'] for r in fresh if N.T.Prior.safe(r))==sorted(sm['success_ids'])
    assert sm['model']==p['evaluation_model']
    C.verify(p,force=True);C.save(folder/'audit.json',dict(state='PASS',rows=28,complete_same_frozen_policy_dual_owncarry_tree_native_reward_prefix=True,
        fourteen_exact_typed_bitwise_receipts_verified=True,all_four_prior_cases_excluded=True,new_native=0,new_learning=0))
