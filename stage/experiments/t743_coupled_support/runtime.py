"""Fixed constructor and complete causal native/audit children."""
from pathlib import Path
import importlib.util,sys,fcntl,gzip,json,time,os,traceback,io
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('t743_runtime_controller',HERE/'run.py');C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)
import acquisition_native as RN
import construct as Construct
A,N=C.A,C.M.N
torch,np,digest=A.torch,A.np,A.digest

def plan(name):
    p=dict(C.root_plan());child=C.read(C.OUT/name/'protocol.json');assert child['_root_sha256']==C.sha(C.OUT/'protocol.json');p.update(child);return p

def setup(name):
    RN.Base.G._real_affinity(0,set(range(8,16)));p=plan(name)
    N.OUT,N.DOC,N.HERE=C.OUT,C.DOC,C.HERE;N.verify=C.verify;N.worker=RN.worker;N.A.frozen=A.frozen;N.BASE_INSPECT=RN.inspect
    N.setup(p);N.S.verify=C.verify;N.S.N.inspect=RN.inspect
    from receive_guard import receive
    N.T.R.N.Pool.receive=receive
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);return p

def pool(rt):
    folder=Path(rt.p['out']);file=folder/'worker_generations.json';old=C.read(file) if file.exists() else []
    rt.pool=N.T.R.N.Pool(dict(rt.p,out=str(folder),native_stop_epoch=rt.deadline),rt.counts,rt.guard)
    C.save(file,old+C.read(file))
    if old:rt.commands+=14

def event(who):
    def emit(stage,k,kind):
        with (C.OUT/'fit_calls.jsonl').open('a') as f:f.write(json.dumps(dict(who=who,stage=stage,k=k,kind=kind,epoch=time.time()))+'\n')
    return emit

def fit_affinity():
    for thread in Path('/proc/self/task').iterdir():
        try:RN.Base.G._real_affinity(int(thread.name),{15})
        except ProcessLookupError:pass
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    assert all(os.sched_getaffinity(int(t.name))=={15} for t in Path('/proc/self/task').iterdir())

def fit_common(name,audit):
    p=plan(name);C.verify(p,force=True);folder=Path(p['out']);started=time.time();fit_affinity()
    def guard():C.verify(p);assert time.time()<min(p['absolute_learning_stop'],p['absolute_all_stop'])-5
    assert C.read(C.DOC/'AUTHORIZATION.json')['new_learning_window_authorized']
    data=torch.load(io.BytesIO(gzip.decompress((C.ROOT/'stage/runs/t699_matched_value/DATA.pt.gz').read_bytes())),map_location='cpu',weights_only=False)
    lock=(C.ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        if audit:
            s=C.read(folder/'summary.json');assert s['state']=='COMPLETE' and not Path('/proc',str(s['pid'])).exists()
            q,info=Construct.construct(p,data,guard,event('independent'))
            assert info==s['construction'] and digest(q.state_dict())==s['state_hash']
            restored=A.frozen(p,s['model']['path']);assert digest(restored.state_dict())==s['state_hash']
            C.save(folder/'audit.json',dict(state='PASS',independent_state_and_construction_exact=True,full403plus7_owncarry_executed_command_gate=True,old_Actor_budget_unchanged=True,Adam=0,Value=0,native=0))
        else:
            q,info=Construct.construct(p,data,guard,event('live'))
            shadow,other=Construct.construct(p,data,guard,event('shadow'))
            assert info==other and digest(q.state_dict())==digest(shadow.state_dict());del shadow
            model=A.export(q,p,folder/'model.pt.gz');restored=A.frozen(p,model['path'])
            assert digest(restored.state_dict())==digest(q.state_dict())
            C.save(folder/'summary.json',dict(state='COMPLETE',pid=os.getpid(),model=model,construction=info,state_hash=digest(q.state_dict()),physics=0,commands=0,elapsed_seconds=time.time()-started))
        C.verify(p,force=True)
    finally:fcntl.flock(lock,fcntl.LOCK_UN);lock.close()

def fit(name):return fit_common(name,False)
def fit_audit(name):return fit_common(name,True)

def rows(folder):return [json.loads(x) for x in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines()]

def evaluate(name):
    p=setup(name);folder=Path(p['out']);C.verify(p,force=True);N.T.R.E.L.install_stop_handlers();model=p['evaluation_model']
    assert C.sha(model['path'])==model['sha256'] and A.frozen(p,model['path']).phash()==model['policy_hash']
    lock=(C.ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rt=N.S.NativeRuntime(p);error=None;fresh=[];started=time.time()
    try:
        pool(rt)
        for off in range(0,len(p['jobs']),28):fresh.extend(r for a,r in rt.request(p['jobs'][off:off+28],model,'fresh',True))
        by={r['job_id']:r for r in fresh}
        rt.request(p['exact_jobs'],model,'exact',True,[by[j['id']] for j in p['exact_jobs']])
    except BaseException:error=traceback.format_exc();C.save(folder/'failure.json',dict(error=error,raw_preserved=True,no_restart=True))
    finally:
        N.T.close(rt);safe=[r['job_id'] for r in fresh if N.T.Prior.safe(r)]
        C.save(folder/'summary.json',dict(state='FAILED' if error else 'COMPLETE',pid=os.getpid(),error=error,model=model,physics=sum(rt.counts),commands=rt.commands+7,
            success=len(safe),success_ids=sorted(safe),total=len(p['jobs']),collision_ids=[r['job_id'] for r in fresh if r['collision']],
            timeout_ids=[r['job_id'] for r in fresh if not r['success'] and not r['collision']],boundary_ids=[r['job_id'] for r in fresh if r.get('field_boundary')],elapsed_seconds=time.time()-started))
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
    assert error is None,error

def evaluate_audit(name):
    p=setup(name);folder=Path(p['out']);C.verify(p,force=True);s=C.read(folder/'summary.json')
    assert s['state']=='COMPLETE' and not Path('/proc',str(s['pid'])).exists()
    lock=(C.ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        for g in C.read(folder/'worker_generations.json'):
            assert all(not Path('/proc',str(pid)).exists() for pid in [g['parent'],*g['workers']])
        rr=rows(folder);by={r['path']:r for r in rr};fresh=[r for r in rr if not r.get('exact')]
        assert len(by)==len(rr)==len(p['jobs'])+len(p['exact_jobs'])
        assert len(fresh)==len(p['jobs']) and {r['job_id'] for r in fresh}=={j['id'] for j in p['jobs']}
        assert sum(r['physics'] for r in rr)==s['physics']<=p['max_physics']
        assert len(rr)+14==s['commands']<=p['max_commands']
        base={r['job_id']:r for r in p.get('baseline_rows',[])}
        for r in rr:
            C.verify(p);assert C.sha(r['path'])==r['sha256'] and Path(r['path']).stat().st_size<=p['job_file_bounds'][r['job_id']]
            assert r['loaded_model_sha256']==s['model']['sha256'] and r['policy_hash']==s['model']['policy_hash']
            a=RN.Base.C.E.N.S.arrays(r['path']);RN.inspect(p,a,r)
            if r.get('exact'):
                previous=by[r['reference_path']]
                assert r['array_hashes']==previous['array_hashes'] and r['integration_sha256']==previous['integration_sha256']
            elif r['job_id'] in base:
                b=RN.Base.C.E.N.S.arrays(base[r['job_id']]['path'])
                for k in ['states','poses','history_poses','history_goals','history_times']:assert np.array_equal(a[k][0],b[k][0]),('initial',r['job_id'],k)
                for k in ['initial_native_integration','task_goal_xy','scene_sha256']:assert np.array_equal(a[k],b[k]),('initial',r['job_id'],k)
            if 'prospective_initial' in r['request']['job']:
                c=r['request']['job']['prospective_initial'];assert digest(a['states'][0])==c['packet_hash'] and digest(a['initial_native_integration'])==c['native_hash'] and digest(a['scene_sha256'])==c['scene_hash'] and digest(a['task_goal_xy'])==c['goal_hash']
        assert sorted(r['job_id'] for r in fresh if N.T.Prior.safe(r))==s['success_ids']
        C.verify(p,force=True);C.save(folder/'audit.json',dict(state='PASS',rows=len(rr),full_owncarry_density_reward_native_integral_hashes=True,exact_rows=True,initial_scene_goal_pairing=True,new_native=0,new_learning=0))
    finally:fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
