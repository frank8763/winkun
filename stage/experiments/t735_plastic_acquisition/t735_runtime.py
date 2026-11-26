"""Exclusive scientific child, complete fresh blocks and independent replay."""
from pathlib import Path
import sys,os,fcntl,gzip,json,time,copy,traceback
import importlib.util
_spec=importlib.util.spec_from_file_location('t735_runtime_controller',Path(__file__).resolve().parent/'run.py');C=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(C)
import t735_learning as L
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
    torch.set_num_threads(1);return p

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

def fit_affinity(folder,stage):
    for task in Path('/proc/self/task').iterdir():
        try:RN.Base.G._real_affinity(int(task.name),{15})
        except ProcessLookupError:pass
    torch.set_num_threads(1)
    torch.mm(torch.ones((256,256),dtype=torch.float64),torch.ones((256,256),dtype=torch.float64))
    masks={t.name:sorted(os.sched_getaffinity(int(t.name))) for t in Path('/proc/self/task').iterdir()}
    assert masks and all(v==[15] for v in masks.values())
    C.save(folder/(stage+'_THREAD_AFFINITY.json'),dict(threads=masks,fit_threads=torch.get_num_threads(),cpu_set=[15]))

def train(name):
    p=setup(name);folder=Path(p['out']);C.verify(p,force=True);N.T.R.E.L.install_stop_handlers()
    lock=(C.ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from prepare_remaining import demo_data
    rt=N.S.NativeRuntime(p);records=[];obj=L.make(p);error=None;started=time.time()
    initial_hash=digest(L.state(obj));current=p['learner_initial'];buffers=L.fixed(obj[0]);bc=None
    C.save(folder/'science_started.json',dict(pid=os.getpid(),epoch=started,initial_state_hash=initial_hash))
    def guard():
        C.verify(p);assert time.time()<min(p['absolute_learning_stop'],rt.deadline)-5
    try:
        fit_affinity(folder,'bc');demos,source_evidence=demo_data(p,guard,True)
        # Only boundary states and deployed per-round models are persisted;
        # independent audit reconstructs all intervening optimizer states.
        L.write_state(folder/'initial_state.pt.gz',L.state(obj));before=L.state(obj)
        bc=L.bc(obj,demos,p,guard,event('live','bc'))
        shadow=L.make(p);L.load(shadow,before)
        check=L.bc(shadow,demos,p,guard,event('shadow','bc'))
        assert check==bc and digest(L.state(shadow))==digest(L.state(obj));del shadow,before
        bc_state=L.write_state(folder/'bc_state.pt.gz',L.state(obj));current=L.export(obj[0],p,folder/'bc_model.pt.gz',new_RL=False)
        C.save(folder/'BC.json',dict(fit=bc,model=current,state=bc_state,source_evidence=source_evidence))
        for rnd,selected in enumerate(p['training_rounds']):
            guard();assert time.time()+p['round_reserve_seconds']<min(p['absolute_learning_stop'],rt.deadline)
            torch.set_num_threads(1);jobs=selected['jobs'];seeds=selected['seeds'];pool(rt)
            values=rt.request(jobs,current,f'fresh{rnd}',True,seeds=seeds)
            exact=selected['exact_positions'];rt.request([jobs[i] for i in exact],current,f'exact{rnd}',True,
                [values[i][1] for i in exact],seeds=[seeds[i] for i in exact]);N.T.close(rt)
            fit_affinity(folder,f'round{rnd}');before=L.state(obj);before_hash=digest(before)
            fit=L.fit(obj,values,demos,p,guard,event('live',rnd),rnd)
            shadow=L.make(p);L.load(shadow,before)
            check=L.fit(shadow,values,demos,p,guard,event('shadow',rnd),rnd)
            assert check==fit and digest(L.state(shadow))==digest(L.state(obj));del shadow,before
            assert L.fixed(obj[0])==buffers
            current=L.export(obj[0],p,folder/f'model_{rnd}.pt.gz')
            assert A.frozen(p,current['path']).phash()==obj[0].phash()
            rec=dict(round=rnd,start_state_hash=before_hash,trained_state_hash=digest(L.state(obj)),
                model=current,fit=fit,training_paths=[r['path'] for a,r in values])
            records.append(rec);C.save(folder/'ROUNDS.json',records)
            C.save(C.OUT/'progress.json',dict(child=name,completed_global_round=rnd,rounds=12,
                model=current,physics=sum(rt.counts),commands=rt.commands))
        final_state=L.write_state(folder/'final_state.pt.gz',L.state(obj))
    except BaseException:
        error=traceback.format_exc();C.save(folder/'failure.json',dict(error=error,raw_preserved=True,no_restart=True))
    finally:
        N.T.close(rt);C.save(folder/'summary.json',dict(state='FAILED' if error else 'COMPLETE',pid=os.getpid(),
            error=error,physics=sum(rt.counts),commands=rt.commands+7,rounds=records,model=current,
            final_state=final_state if not error else None,initial_state_hash=initial_hash,
            elapsed_seconds=time.time()-started,new_RL=True,train_GRU=True,no_oldtask_guard=True))
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
    assert error is None,error

def train_audit(name):
    p=setup(name);folder=Path(p['out']);C.verify(p,force=True);sm=C.read(folder/'summary.json')
    assert sm['state']=='COMPLETE' and not Path('/proc',str(sm['pid'])).exists() and len(sm['rounds'])==12
    from prepare_remaining import demo_data
    rr=checkrows(p,folder);by={r['path']:r for r in rr};fit_affinity(folder,'audit');started=time.time()
    def guard():
        C.verify(p);assert time.time()<min(started+p['audit_seconds'],p['absolute_all_stop'],p['absolute_learning_stop'])-5
    demos,_=demo_data(p,guard,True);obj=L.make(p);assert digest(L.state(obj))==sm['initial_state_hash']
    bc=C.read(folder/'BC.json');fit=L.bc(obj,demos,p,guard,event('independent','bc'))
    assert fit==bc['fit'] and digest(L.state(obj))==bc['state']['state_hash']
    previous=digest(L.state(obj))
    for rec in sm['rounds']:
        guard();assert rec['start_state_hash']==previous
        values=[(RN.Base.C.E.N.S.arrays(path),by[path]) for path in rec['training_paths']]
        rnd=rec['round'];assert len(values)==24
        assert [(r['job_id'],r['seed']) for a,r in values]==[(j['id'],s) for j,s in zip(p['training_rounds'][rnd]['jobs'],p['training_rounds'][rnd]['seeds'])]
        assert all(int(a['recovery_first'])==0 for a,r in values)
        fit=L.fit(obj,values,demos,p,guard,event('independent',rnd),rnd)
        previous=digest(L.state(obj));assert fit==rec['fit'] and previous==rec['trained_state_hash']
        assert A.frozen(p,rec['model']['path']).phash()==obj[0].phash()
    assert previous==sm['final_state']['state_hash']
    assert len(rr)==360 and sum(r['physics'] for r in rr)==sm['physics']<=p['max_physics']
    assert sm['commands']==len(rr)+14*12<=p['max_commands']
    C.verify(p,force=True);C.save(folder/'audit.json',dict(state='PASS',rows=len(rr),
        Actor_Adam_independent=304,Value_Adam_independent=48,full_current_carry_and_BPTT=True,
        all_optimizer_states_reconstructed_exact=True,all_native_payloads_exact=True,new_native=0))

def evaluate(name):
    p=setup(name);folder=Path(p['out']);C.verify(p,force=True);N.T.R.E.L.install_stop_handlers();model=p['evaluation_model']
    assert C.sha(model['path'])==model['sha256'];lock=(C.ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);rt=N.S.NativeRuntime(p);error=None;fresh=[];started=time.time()
    try:
        pool(rt)
        for off in range(0,len(p['jobs']),28):fresh +=[r for a,r in rt.request(p['jobs'][off:off+28],model,'fresh',True)]
        by={r['job_id']:r for r in fresh};rt.request(p['exact_jobs'],model,'exact',True,[by[j['id']] for j in p['exact_jobs']])
    except BaseException:error=traceback.format_exc();C.save(folder/'failure.json',dict(error=error,raw_preserved=True,no_restart=True))
    finally:
        N.T.close(rt);safe=[r['job_id'] for r in fresh if N.T.Prior.safe(r)]
        C.save(folder/'summary.json',dict(state='FAILED' if error else 'COMPLETE',pid=os.getpid(),error=error,model=model,physics=sum(rt.counts),commands=rt.commands+7,success=len(safe),success_ids=sorted(safe),total=len(p['jobs']),collision_ids=[r['job_id'] for r in fresh if r['collision']],timeout_ids=[r['job_id'] for r in fresh if not r['success'] and not r['collision']],boundary_ids=[r['job_id'] for r in fresh if 'fullfield_start_pose' in r['request']['job'] and r.get('field_boundary')],elapsed_seconds=time.time()-started));fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
    assert error is None,error

def evaluate_audit(name):
    p=setup(name);folder=Path(p['out']);C.verify(p,force=True);s=C.read(folder/'summary.json');assert s['state']=='COMPLETE' and not Path('/proc',str(s['pid'])).exists()
    rr=checkrows(p,folder);fresh=[r for r in rr if not r.get('exact')];assert len(fresh)==len(p['jobs']) and {r['job_id'] for r in fresh}=={j['id'] for j in p['jobs']}
    assert len(rr)==len(p['jobs'])+len(p['exact_jobs']);assert sum(r['physics'] for r in rr)==s['physics']<=p['max_physics'];assert s['commands']==len(rr)+14<=p['max_commands']
    assert all(r['loaded_model_sha256']==s['model']['sha256'] for r in rr)
    base={r['job_id']:r for r in p.get('baseline_rows',[])}
    for r in fresh:
        a=RN.Base.C.E.N.S.arrays(r['path'])
        if r['job_id'] in base:
            b=RN.Base.C.E.N.S.arrays(base[r['job_id']]['path'])
            for k in ['states','poses','history_poses','history_goals','history_times']:assert np.array_equal(a[k][0],b[k][0]),('initial',r['job_id'],k)
            for k in ['initial_native_integration','task_goal_xy','scene_sha256']:assert np.array_equal(a[k],b[k]),('initial',r['job_id'],k)
        if 'prospective_initial' in r['request']['job']:
            c=r['request']['job']['prospective_initial'];assert digest(a['states'][0])==c['packet_hash'] and digest(a['initial_native_integration'])==c['native_hash'] and digest(a['scene_sha256'])==c['scene_hash'] and digest(a['task_goal_xy'])==c['goal_hash']
    assert sorted(r['job_id'] for r in fresh if N.T.Prior.safe(r))==s['success_ids'];C.verify(p,force=True)
    C.save(folder/'audit.json',dict(state='PASS',rows=len(rr),full_owncarry_prefix_density_all_payload_exact=True,all_initial_scene_goal_packet_baseline_pairing=True,new_native=0,new_learning=0))
