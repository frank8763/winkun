"""Exclusive scientific child, complete fresh blocks and independent replay."""
from pathlib import Path
import sys,os,fcntl,gzip,json,time,copy,traceback
import importlib.util
_spec=importlib.util.spec_from_file_location('t750_runtime_controller',Path(__file__).resolve().parent/'run.py');C=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(C)
L=C.A
sys.path.insert(0,str(Path(__file__).resolve().parent))
import acquisition_native as RN
A,N=C.A,C.M.N
torch,np,digest=L.torch,L.np,L.digest

def setup(name):
    RN.Base.G._real_affinity(0,set(range(8,16)));p=dict(C.root_plan());child=C.read(C.OUT/name/'protocol.json');assert child['_root_sha256']==C.sha(C.OUT/'protocol.json');p.update(child)
    N.OUT,N.DOC,N.HERE=C.OUT,C.DOC,C.HERE;N.verify=C.verify;N.worker=RN.worker;N.A.frozen=A.frozen;N.BASE_INSPECT=RN.inspect
    N.setup(p);N.S.verify=C.verify;N.S.N.inspect=RN.inspect
    from receive_guard import receive
    N.T.R.N.Pool.receive=receive
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);return p

def pool(rt):
    folder=Path(rt.p['out']);file=folder/'worker_generations.json';old=C.read(file) if file.exists() else []
    rt.pool=N.T.R.N.Pool(dict(rt.p,out=str(folder),native_stop_epoch=rt.deadline),rt.counts,rt.guard)
    new=C.read(file);C.save(file,old+new)
    if old:rt.commands+=14

def event(who,rnd):
    def emit(kind,stage,k):
        with (C.OUT/'fit_calls.jsonl').open('a') as f:f.write(json.dumps(dict(who=who,round=rnd,kind=kind,stage=stage,k=k))+'\n')
    return emit

def rows(folder):return [json.loads(x) for x in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines()]
def checkrows(p,folder):
    values=rows(folder);by={r['path']:r for r in values};assert len(by)==len(values)
    for r in values:
        C.verify(p);assert Path(r['path']).stat().st_size<=p['job_file_bounds'][r['job_id']];assert C.sha(r['path'])==r['sha256'] and C.sha(r['request']['model'])==r['loaded_model_sha256']
        RN.inspect(p,RN.Base.C.E.N.S.arrays(r['path']),r)
        if r.get('exact'):assert r['array_hashes']==by[r['reference_path']]['array_hashes'] and r['integration_sha256']==by[r['reference_path']]['integration_sha256']
    return values

def evaluate(name):
    p=setup(name);folder=Path(p['out']);C.verify(p,force=True);N.T.R.E.L.install_stop_handlers();model=p['evaluation_model'];assert C.sha(model['path'])==model['sha256'];lock=(C.ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);rt=N.S.NativeRuntime(p);error=None;fresh=[];started=time.time()
    try:
        pool(rt);fresh=[r for a,r in rt.request(p['jobs'],model,'stochastic',True,seeds=p['common_seeds'])];rt.request(p['exact_jobs'],model,'exact_stochastic',True,fresh,seeds=p['common_seeds'])
    except BaseException:error=traceback.format_exc();C.save(folder/'failure.json',dict(error=error,raw_preserved=True,no_retry=True))
    finally:
        N.T.close(rt);C.save(folder/'summary.json',dict(state='FAILED' if error else 'COMPLETE',pid=os.getpid(),error=error,model=model,physics=sum(rt.counts),commands=rt.commands+7,success=sum(N.T.Prior.safe(r) for r in fresh),total=len(p['jobs']),collision=sum(r['collision'] for r in fresh),timeout=sum(not r['success'] and not r['collision'] for r in fresh),elapsed_seconds=time.time()-started,new_learning=0));fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
    assert error is None,error

def evaluate_audit(name):
    p=setup(name);folder=Path(p['out']);C.verify(p,force=True);sm=C.read(folder/'summary.json');assert sm['state']=='COMPLETE' and not Path('/proc',str(sm['pid'])).exists();rr=checkrows(p,folder);fresh=[r for r in rr if not r.get('exact')];assert len(rr)==12 and len(fresh)==6
    assert [(r['job_id'],r['seed']) for r in fresh]==[(j['id'],s) for j,s in zip(p['jobs'],p['common_seeds'])]
    assert all(r['loaded_model_sha256']==sm['model']['sha256'] and r['policy_hash']==sm['model']['policy_hash'] for r in rr)
    base={r['job_id']:r for r in p['baseline_rows']}
    for r in fresh:
        a=RN.Base.C.E.N.S.arrays(r['path']);b=RN.Base.C.E.N.S.arrays(base[r['job_id']]['path'])
        for key in ['initial_native_integration','task_goal_xy','scene_sha256']:assert np.array_equal(a[key],b[key]),(r['job_id'],key)
        for key in ['states','poses','history_poses','history_goals','history_times']:assert np.array_equal(a[key][0],b[key][0]),(r['job_id'],key)
    assert sum(r['physics'] for r in rr)==sm['physics']<=p['max_physics'];assert sm['commands']==len(rr)+14<=p['max_commands'];assert sm['success']==sum(N.T.Prior.safe(r) for r in fresh);C.verify(p,force=True);C.save(folder/'audit.json',dict(state='PASS',rows=12,exact_repeat_all_payload_prefix_density_owncarry=True,deterministic_initial_scene_native_goal_exact=True,seed_schedule_exact=True,new_native=0,new_learning=0))
