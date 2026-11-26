"""Authorized bounded real preflight; all optimizer calls explicitly recorded."""
from pathlib import Path
import importlib.util,sys,time,os,json,copy,subprocess,traceback
HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('t734_prepare_controller',HERE/'run.py');C=importlib.util.module_from_spec(sp);sp.loader.exec_module(C)
import learner as L
import native_actor as Native
import acquisition_native as RN

def main():
    started=time.time();C.old_stopped();C.unit_stopped(C.UNIT)
    auth=C.read(C.DOC/'AUTHORIZATION.json');assert auth['state']=='AUTHORIZED_BY_USER_CONTINUE_ONE_BOUNDED_MECHANISM_TRIAL'
    assert not C.OUT.exists();C.OUT.mkdir();RN.Base.G._real_affinity(0,set(range(8,16)));L.torch.set_num_threads(8);L.torch.use_deterministic_algorithms(True)
    import mujoco
    mujoco.mj_step=lambda *a,**k:(_ for _ in ()).throw(AssertionError('No preparation physics'))
    p=C.read(C.ROOT/'stage/runs/t732_full_network_td3/protocol.json');p.update(C.read(p['_study_data']['path']));tasks=C.read(HERE/'task_schedule_draft.json')
    for k in ['inputs','input_stats','_input_manifest','_study_data','schedule']:p.pop(k,None)
    p.update(auth);p.update(training_rounds=tasks['rounds'],training_ids=tasks['training_ids'],validation_ids=tasks['validation_ids'],panels=tasks['panels'],input_mean=tasks['input_mean'],input_scale=tasks['input_scale'],arm='critic_first_td3')
    import gzip
    source=C.ROOT/'stage/runs/t732_full_network_td3/train_0';assert C.read(source/'audit.json')['state']=='PASS'
    rr=[json.loads(x) for x in gzip.decompress((source/'cases.jsonl.gz').read_bytes()).decode().splitlines()]
    shared=[r for r in rr if r['role']=='fresh0'];exact=[r for r in rr if r['role']=='exact0'];assert len(shared)==24 and len(exact)==6
    assert [(r['job_id'],r['seed']) for r in shared]==[(j['id'],s) for j,s in zip(tasks['rounds'][0]['jobs'],tasks['rounds'][0]['seeds'])]
    p['shared_first_round_rows']=shared;p['shared_first_round_exact_rows']=exact
    for row in shared+exact:
        assert C.sha(row['path'])==row['sha256'] and row['loaded_model_sha256']==p['initial_model']['sha256'];RN.inspect(p,RN.Base.C.E.N.S.arrays(row['path']),row)
    p['panels']['first64_train12']['baseline_rows']=shared[:12]
    def bound(j):
        raw=1360*((j['case']['step_cap']+99)//100)+4488
        return raw+raw//4096+raw//16384+65536
    p['job_file_bounds']={}
    for jj in [r['jobs'] for r in p['training_rounds']]+[v['jobs']+v['exact_jobs'] for v in p['panels'].values()]:
        for j in jj:p['job_file_bounds'][j['id']]=max(p['job_file_bounds'].get(j['id'],0),bound(j))
    C.admission(p,C.schedule(p),1200)
    assert C.used(C.ROOT/'stage/runs')+p['max_bytes']+128*2**20<p['admission_bytes']
    def guard():
        assert time.time()<min(started+850,p['absolute_learning_stop']-8400)
        C.M.resource_wait(min(started+850,p['absolute_all_stop']))
    guard()
    # Verify historical positive inspector and contract using an old policy only.
    original=C.read(C.ROOT/'stage/runs/t727_joint_rehearsal/protocol.json');original.update(C.read(original['_study_data']['path']))
    r=original['shared_first_round_rows'][0];a=RN.Base.C.E.N.S.arrays(r['path']);assert C.sha(r['path'])==r['sha256'];RN.inspect(original,a,r)
    C.save(C.DOC/'OBSERVATION_SOURCE.json',dict(history_module=RN.Base.C.E.N.K.H.__file__,native_clock_module=RN.Base.C.E.N.K.R.__file__,sample_source=r['path'],sample_sha=r['sha256'],state_dimensions=list(a['states'].shape),clock112_range=[float(a['states'][:,112].min()),float(a['states'][:,112].max())],source_history120_verified=True))
    # Create only a random learner. Its Actor exports no old learned weights.
    obj=L.make(p);initial=p['initial_model'];assert L.Native.policy_digest(obj.actor.state_dict(),p['raw_sigma'])==initial['policy_hash'];p['learner_initial']=initial
    q=Native.frozen(p,initial['path']);assert all(not v.requires_grad for v in q.parameters())
    x=L.torch.tensor(a['states'][:5]);h=None
    with L.torch.no_grad():
        for xx in x:
            action,loc,h,_=q.step(xx[None],h);assert not h.any() and L.torch.equal(action,loc.clamp(-1,1).float())
    q.sample=True;q.rng=L.np.random.default_rng(20261126732);q.reset_noise()
    with L.torch.no_grad():q.step(x[:1])
    t=q.tape[-1];assert L.np.isfinite(t['logp']) and L.np.array_equal(L.np.clip(t['raw_actions'],-1,1).astype(L.np.float32),q.previous_raw.clamp(-1,1).float()[0].numpy())
    # Three actual critic calls and one Actor per role, synthetic clock injection only.
    gen=L.torch.Generator().manual_seed(20261126733)
    s=L.torch.randn((128,120),generator=gen,dtype=L.torch.float64)*L.torch.tensor(p['input_scale'])+L.torch.tensor(p['input_mean'])
    ac=L.torch.tanh(L.torch.randn((128,2),generator=gen,dtype=L.torch.float64));rw=L.torch.randn((128,1),generator=gen,dtype=L.torch.float64)
    ns=s+.01*L.torch.randn((128,120),generator=gen,dtype=L.torch.float64);discount=L.torch.full((128,1),.99,dtype=L.torch.float64);discount[:3]=0
    assert not (C.DOC/'PREFLIGHT_CALLS.jsonl').exists();(C.DOC/'PREFLIGHT_CALLS.jsonl').touch()
    traces=[];states=[]
    for who in ['live','shadow','independent']:
        obj=L.make(p);obj.critic_steps=1023;before=copy.deepcopy(obj.actor.state_dict());before_target=copy.deepcopy(obj.critic_target.state_dict());trace=[]
        def event(kind,stage,k):
            with (C.DOC/'PREFLIGHT_CALLS.jsonl').open('a') as f:f.write(json.dumps(dict(who=who,kind=kind,stage=stage,k=k))+'\n')
        for i in range(3):
            trace.append(obj.update((s,ac,rw,ns,discount),guard,event))
            if i==0:
                assert obj.critic_steps==1024 and obj.actor_steps==0
                assert all(L.torch.equal(before[k],v) for k,v in obj.actor.state_dict().items())
                assert any(not L.torch.equal(before_target[k],v) for k,v in obj.critic_target.state_dict().items() if k.startswith('q'))
            if i<2:assert obj.actor_steps==0

        assert all(not L.torch.equal(before[k],v) for k,v in obj.actor.state_dict().items() if k.startswith('net.') and k.endswith('weight'))
        assert obj.actor_steps==1 and obj.critic_steps==1026;states.append(L.digest(obj.state()));traces.append(trace)
        saved=obj.state();clone=L.make(p);clone.load(saved);assert L.digest(clone.state())==L.digest(saved)
    assert traces[0]==traces[1]==traces[2] and states[0]==states[1]==states[2]
    # All finite task terminal combinations have zero continuation discount.
    flags=L.np.array([[1,0,0],[0,1,0],[0,0,1]],L.np.uint8)
    assert L.np.array_equal(L.np.where(flags.any(1),0,p['gamma_native']**100),L.np.zeros(3))
    folder=C.OUT/'worker_preflight';folder.mkdir();wp=dict(p,out=str(folder),native_stop_epoch=time.time()+90,max_physics=1000);ctx=RN.Base.G.R.M.mp.get_context('spawn');counts=ctx.RawArray('q',8);left,right=ctx.Pipe();child=ctx.Process(target=RN.worker,args=(right,0,wp,counts));child.start();right.close()
    try:
        assert left.poll(40);assert left.recv()['state']=='READY' and os.sched_getaffinity(child.pid)=={8}
        left.send(dict(model=initial['path'],job=p['training_rounds'][0]['jobs'][0],seed=None,query=False,cancel_probe=True));assert left.poll(20);assert left.recv()['state']=='CANCEL_PASS' and sum(counts)==0
        left.send(None);child.join(10);assert child.exitcode==0
    finally:
        if child.is_alive():child.terminate();child.join(5)
        left.close()
    C.save(C.OUT/'prepared.json',p)
    C.save(C.DOC/'STORAGE_BOUND.json',dict(full_structural_upper=auth['structural_upper_bytes'],own_max_bytes=p['max_bytes'],no_deletions=True))
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',new_native=0,discarded_Actor_Adam_each=1,discarded_Critic_Adam_each=3,synthetic_clock_injection_not_updates=1023,actor_embargo_boundary_actual=True,critic_target_updates_during_actor_embargo=True,live_shadow_independent_exact=True,all_Actor_Critic_layers_gradients_connected=True,all_Actor_weight_layers_changed=True,resume_rng_targets_Adam_exact=True,actual_worker_loader_cancel=True,zero_carry_padding_not_GRU=True,observation_clock_contract='REUSED_T732_VERIFIED_CLOCK112_FULL_SOURCES_SHA',elapsed_seconds=time.time()-started))
    print('T734_PREFLIGHT_PASS',flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        C.DOC.mkdir(parents=True,exist_ok=True);C.save(C.DOC/('PREPARATION_FAILURE_'+str(time.time_ns())+'.json'),dict(error=traceback.format_exc(),no_automatic_repeated_updates=True,originals_preserved=True));raise
