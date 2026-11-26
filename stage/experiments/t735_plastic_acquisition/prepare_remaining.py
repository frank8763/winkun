"""One bounded real preparation: full source audit and discarded optimizer calls."""
from pathlib import Path
import copy, fcntl, gzip, importlib.util, json, os, resource, subprocess, sys, time, traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t735_prepare_controller',HERE/'run.py')
C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
sys.path.insert(0,str(HERE))
import t735_learning as L
import acquisition_native as RN

def demo_data(p,guard,full_audit=False):
    result=[];manifests={};evidence=[]
    by={r['job_id']:r for r in p['panels']['exposed174']['baseline_rows']}
    for row in p['demo_sources']:
        guard();path=Path(row['path']);assert C.sha(path)==row['sha256']
        manifest=path.parent.parent/'cases.jsonl.gz'
        if manifest not in manifests:
            manifests[manifest]={r['path']:r for r in map(json.loads,gzip.decompress(manifest.read_bytes()).decode().splitlines())}
        r=manifests[manifest][str(path)];a=RN.Base.C.E.N.S.arrays(path)
        assert r['job_id']==row['id'] and C.sha(r['request']['model'])==r['loaded_model_sha256']
        assert r['success'] and not r['collision'] and not r.get('field_boundary',False)
        assert not a['stochastic'].any() and not a['ownership'].any()
        assert not a['end_flags'][:-1].any() and a['end_flags'][-1,1] and a['end_flags'][-1].sum()==1
        assert all(L.digest(v)==r['array_hashes'][k] for k,v in a.items())
        base=by[row['id']]
        for key in ['initial_native_integration','task_goal_xy','scene_sha256']:
            assert r['array_hashes'][key]==base['array_hashes'][key],(row['id'],key)
        with L.np.load(base['path'],allow_pickle=False) as b:
            for key in ['states','poses','history_poses','history_goals','history_times']:
                assert L.np.array_equal(a[key][0],b[key][0]),(row['id'],key)
        assert L.np.array_equal(a['states'][1:,117:119],a['actions'][:-1])
        if full_audit:
            RN.Base.P.frozen=C.A.frozen
            source_protocol=C.read(path.parents[2]/'protocol.json')
            source_p=dict(p,raw_sigma=source_protocol['raw_sigma'])
            RN.F.M.audit_full_history(source_p,dict(r,teacher=False),a)
        assert int(a['native_counts'].sum())==r['physics']<=r['request']['job']['case']['step_cap']
        result.append(dict(id=row['id'],x=L.torch.tensor(a['states'],dtype=L.torch.float64),
            y=L.torch.tensor(a['actions'],dtype=L.torch.float64)))
        evidence.append(dict(id=row['id'],path=str(path),sha256=row['sha256'],model_sha256=r['loaded_model_sha256'],
            decisions=len(a['states']),complete_source_owncarry_reward_clock_actions=full_audit))
    assert len(result)==12 and {g['id'] for g in result}==set(p['training_ids'])
    assert not set(p['validation_ids']) & {g['id'] for g in result}
    return result,evidence

def main():
    started=time.time();C.old_stopped();C.unit_stopped(C.UNIT)
    assert C.OUT.exists() and (C.DOC/'PREPARATION_FAILURE.json').exists()
    prior=C.read(C.DOC/'PREPARATION_PID.json');assert not Path('/proc',str(prior['pid'])).exists()
    assert not (C.DOC/'PREFLIGHT_CALLS.jsonl').exists()
    a=C.read(C.DOC/'AUTHORIZATION.json');assert a['preparation_authorized']
    deadline=min(prior['deadline'],a['absolute_learning_stop']-10)
    assert time.time()+120<deadline,'Insufficient complete preflight window'
    lock=(C.ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ledger=C.read(C.C.WEEKEND/'LEDGER.json')
    entry=next(x for x in ledger['new_thursday_experiments'] if x['id']=='T735_PREPARATION')
    assert entry['state']=='RESERVED' and entry['science_seconds_charged_upper']==900
    p=C.read(C.ROOT/'stage/runs/t727_joint_rehearsal/protocol.json');p.update(C.read(p['_study_data']['path']))
    for k in ['inputs','input_stats','_input_manifest','_study_data','schedule']:p.pop(k,None)
    p.update(a);tasks=C.read(C.ROOT/'stage/experiments/t732_full_network_td3/task_schedule_draft.json')
    p['training_ids']=tasks['training_ids'];p['validation_ids']=tasks['validation_ids']
    p['training_rounds']=copy.deepcopy(tasks['rounds'][:12])
    for rnd in p['training_rounds']:
        rnd['seeds']=[[20261126735,rnd['round'],i] for i in range(24)]
        rnd.pop('critic_updates',None);rnd.pop('actor_updates',None)
    p['panels']={k:p['panels'][k] for k in ['old403','exposed174','prospective24']}
    p['demo_sources']=C.read(C.ROOT/'stage/docs/day_20261126/NEXT_AFTER_T734_SOURCE_INVENTORY.json')['candidate_training_sources']
    p.update(arm='plastic_acquisition',train_GRU=True,new_learning=True,new_RL=True,bc_steps=256,
        rounds=12,epochs=4,clip=.2,actor_lr=.0003,value_lr=.001,seed=20261126735,
        demo_lambda0=.1,demo_decay=.95,gae_lambda=1.,fit_threads=1,
        max_bytes=704*2**20,child_bytes=384*2**20,admission_bytes=int(9.5*2**30),
        raw_sigma=[.2,.2],gamma_native=.999966667222216,max_Actor_Adam_each=306,max_Value_Adam_each=49)
    def guard():
        assert time.time()<deadline,'Original preparation/learning deadline'
        C.C.resources()
    guard();RN.Base.G._real_affinity(0,{15});L.torch.set_num_threads(1);L.torch.use_deterministic_algorithms(True)
    import mujoco
    mujoco.mj_step=lambda *x,**kw:(_ for _ in ()).throw(AssertionError('No preparation physics'))
    C.save(C.DOC/'PREPARATION_REMAINING_PID.json',dict(pid=os.getpid(),deadline=deadline,epoch=time.time(),native=0))
    demos,evidence=demo_data(p,guard,True)
    C.save(C.DOC/'SOURCE_CONTRACT.json',dict(state='PASS_FULL_STORED_HISTORY_CONTRACT',rows=evidence,
        no_new_native=True,no_student_closed_loop_success_claim=True))
    # Full sequence/recomputed readout agrees with the inherited deployment path.
    obj=L.make(p);q=obj[0];x=demos[0]['x'];initial=L.state(obj)
    with L.torch.no_grad():
        current,_=L.sequence(q,x);reference=q.sequence(x)
        assert float((current-reference).abs().max())<1e-10
        h=None;seq=[];q.sample=False;q.rng=None;q.reset_noise()
        for xx in x:
            _,mu,h,_=q.step(xx[None],h);seq.append(mu[0])
        error=float((current-L.torch.stack(seq)).abs().max());assert error<1e-10
    # Compare gradients on a short real prefix before any update.
    small=x[:8];grads=[]
    for checkpointed in [False,True]:
        q.zero_grad(set_to_none=True);loc,_=L.sequence(q,small,checkpointed)
        loc.square().sum().backward()
        assert all(v.grad is not None for v in q.parameters())
        grads.append(L.torch.cat([v.grad.flatten() for v in q.parameters()]).clone())
    grad_error=float((grads[0]-grads[1]).abs().max());assert grad_error<1e-10
    gradient_calls=2
    path=C.DOC/'PREFLIGHT_CALLS.jsonl';assert not path.exists();path.touch()
    def emit(who,phase):
        def event(kind,stage,k):
            guard()
            with path.open('a') as f:f.write(json.dumps(dict(who=who,phase=phase,kind=kind,stage=stage,k=k))+'\n')
        return event
    bc_traces=[];bc_hashes=[];bc_times=[]
    for who in ['live','shadow','independent']:
        guard();obj=L.make(p);ts=time.time()
        bc_traces.append(L.bc(obj,demos,p,guard,emit(who,'bc'),1));bc_times.append(time.time()-ts)
        bc_hashes.append(L.digest(L.state(obj)));gradient_calls+=12
        clone=L.make(p);L.load(clone,L.state(obj));assert L.digest(L.state(clone))==bc_hashes[-1]
    assert bc_traces[0]==bc_traces[1]==bc_traces[2] and len(set(bc_hashes))==1
    # Reuse two already audited B0 stochastic histories for discarded PG checks.
    candidates=[r for r in p['shared_first_round_rows'] if r['seed'] is not None]
    chosen=candidates[-2:];values=[]
    for row in chosen:
        guard();assert C.sha(row['path'])==row['sha256']
        arr=RN.Base.C.E.N.S.arrays(row['path']);RN.inspect(p,arr,row);values.append((arr,row))
    assert len(values)==2
    pg_traces=[];pg_hashes=[];pg_times=[]
    for who in ['live','shadow','independent']:
        guard();obj=L.make(p);ts=time.time()
        pg_traces.append(L.fit(obj,values,demos,p,guard,emit(who,'pg'),0,1));pg_times.append(time.time()-ts)
        pg_hashes.append(L.digest(L.state(obj)));gradient_calls+=len(values)+12+1
    assert pg_traces[0]==pg_traces[1]==pg_traces[2] and len(set(pg_hashes))==1
    bad=copy.deepcopy(values[0][0]);bad['rewards'][0]+=.001
    try:RN.inspect(p,bad,values[0][1])
    except AssertionError:pass
    else:raise AssertionError('Corrupt reward payload accepted')
    # Bound full new arrays, checkpoint originals, trace and metadata. No deletion.
    def bound(j):
        raw=1360*((j['case']['step_cap']+99)//100)+4488
        return raw+raw//4096+raw//16384+65536
    p['job_file_bounds']={}
    for jobs in [r['jobs'] for r in p['training_rounds']]+[v['jobs']+v['exact_jobs'] for v in p['panels'].values()]:
        for j in jobs:p['job_file_bounds'][j['id']]=max(p['job_file_bounds'].get(j['id'],0),bound(j))
    raw_bytes=sum(sum(bound(j) for j in r['jobs'])+sum(bound(r['jobs'][i]) for i in r['exact_positions']) for r in p['training_rounds'])
    raw_bytes+=sum(sum(bound(j) for j in v['jobs']+v['exact_jobs']) for v in p['panels'].values())
    structural=raw_bytes+13*3*2**20+3*6*2**20+48*2**20
    assert structural<p['max_bytes'],(structural,p['max_bytes'])
    outside=C.used(C.ROOT/'stage/runs')-C.used(C.OUT)
    assert outside+p['max_bytes']+128*2**20<p['admission_bytes']
    p['train_max_physics']=sum(sum(j['case']['step_cap'] for j in r['jobs'])+sum(r['jobs'][i]['case']['step_cap'] for i in r['exact_positions']) for r in p['training_rounds'])
    C.save(C.OUT/'prepared.json',p)
    result=dict(state='KERNEL_AND_STORED_DATA_PASS_PIPELINE_PENDING',full_sequence_step_error=error,
        checkpoint_gradient_max_error=grad_error,trainable_parameters=87780,train_GRU=True,
        preflight_Actor_each=2,preflight_Value_each=1,gradient_backwards=gradient_calls,
        full_bc_step_seconds=bc_times,two_episode_pg_step_seconds=pg_times,
        memory_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        structural_bytes=structural,raw_upper_bytes=raw_bytes,own_max_bytes=p['max_bytes'],
        actual_seconds=time.time()-started,independent_exact=True,resume_exact=True,
        native=0,real_worker_helper='PENDING',scientific_registered=False)
    C.save(C.DOC/'KERNEL_PREFLIGHT.json',result)
    ledger=C.read(C.C.WEEKEND/'LEDGER.json');entry=next(x for x in ledger['new_thursday_experiments'] if x['id']=='T735_PREPARATION')
    entry.update(state=result['state'],actual_seconds=result['actual_seconds'],actual_Actor_each=2,actual_Value_each=1,
        gradient_backwards=gradient_calls,raw_and_models_preserved=True)
    C.save(C.C.WEEKEND/'LEDGER.json',ledger)
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'PREPARATION_REMAINING_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),
            originals_preserved=True,no_scientific_restart=True))
        raise
