"""Bounded real disposable three-role preflight; no native steps."""
from pathlib import Path
import importlib.util, sys, json, gzip, copy, time, os, subprocess, traceback, math
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t751_prepare_controller',HERE/'run.py')
C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
import acquisition_native as RN
import t751_learning as L
v_spec=importlib.util.spec_from_file_location('t751_preflight_runtime',HERE/'runtime.py')
V=importlib.util.module_from_spec(v_spec);v_spec.loader.exec_module(V)
A,np,torch=C.A,C.A.np,C.A.torch


def rows(folder):return [json.loads(x) for x in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines()]


def main():
    start=time.time();stop=C.read(C.DOC/'PREPARATION_BOUND.json')['absolute_preparation_stop'];assert start<stop
    C.old_stopped();C.unit_stopped(C.UNIT);assert C.OUT.exists() and not list(C.OUT.iterdir())
    assert Path(L.__file__).resolve()==HERE/'t751_learning.py' and Path(V.__file__).resolve()==HERE/'runtime.py'
    RN.Base.G._real_affinity(0,{15});torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    import mujoco
    def forbidden(*a,**kw):raise AssertionError('T751 preflight permits no native')
    mujoco.mj_step=forbidden
    p=C.read(C.ROOT/'stage/runs/t750_recovery_signal_pilot/protocol.json');p.update(C.read(p['_study_data']['path']))
    for k in ['inputs','input_stats','_input_manifest','_study_data','schedule']:p.pop(k,None)
    signal=C.read(C.ROOT/'stage/docs/weekend_20261127_29/t750/PAIRED_RESULTS.json')
    assert signal['complete'] and signal['eligible_for_independent_learning_protocol']
    p.update(C.read(C.DOC/'AUTHORIZATION.json'));p.update(id='T751_COMMITTED_RECOVERY_RL',new_learning=True,
        initial_recovery=p['evaluation_model'],actor_lr=1e-4,rounds=16,child_bytes=184*2**20,
        model_max_bytes=int(3.25*2**20),compact_bytes=128*2**10,
        max_Actor_Adam_each=17,max_Value_Adam_each=0,raw_sigma=[.05,.05])
    assert C.outside_bytes()+p['max_bytes']+p['margin_bytes'] < p['admission_bytes']
    p['initial_architecture']=L.load(p['initial_recovery']['path'])['architecture']
    assert p['initial_architecture']=='T699_frozen_T694_replay_MLP_residual'
    train=copy.deepcopy(p['panels']['pilot3']);assert len(train['jobs'])==6
    previous=C.read(C.ROOT/'stage/runs/t749_terminal_option_contract/protocol.json');previous.update(C.read(previous['_study_data']['path']))
    target=copy.deepcopy(previous['panels']['target4']);assert len(target['jobs'])==4
    p['baseline_hybrid_policy_hash']=previous['evaluation_model']['policy_hash']
    p['panels']=dict(train3=train,target4=target)
    p['round_seeds']=[[[20261127751,k,i,peer] for i in range(3) for peer in range(2)] for k in range(16)]
    assert not set(map(tuple,p['round_seeds'][0])) & set(map(tuple,train['common_seeds']))
    files={p['initial_recovery']['path']}
    pilot=C.ROOT/'stage/runs/t750_recovery_signal_pilot/sampled3'
    assert C.read(pilot/'audit.json')['state']=='PASS'
    pilot_rows=[r for r in rows(pilot) if not r.get('exact')];assert len(pilot_rows)==6
    files.update(str(pilot/f) for f in ['summary.json','audit.json','cases.jsonl.gz'])
    def guard():
        assert time.time()<stop;C.C.resources()
    # Numerical derivative of the retained latent law, including clipped tails.
    mu=torch.tensor([[-1.3,.2],[.9,1.3]],dtype=torch.float64,requires_grad=True)
    raw=torch.tensor([[-1.4,.25],[1.12,1.4]],dtype=torch.float64)
    value=L.latent_score(mu,raw,[.05,.05]);grad=torch.autograd.grad(value,mu)[0]
    analytic=(raw-mu.detach())/(.05**2);assert torch.allclose(grad,analytic,atol=1e-12,rtol=1e-12)
    finite=[]
    for i in range(mu.numel()):
        plus=mu.detach().clone();minus=mu.detach().clone();plus.reshape(-1)[i]+=1e-6;minus.reshape(-1)[i]-=1e-6
        fd=float((L.latent_score(plus,raw,[.05,.05])-L.latent_score(minus,raw,[.05,.05]))/2e-6)
        assert abs(fd-float(grad.reshape(-1)[i]))<1e-7;finite.append(fd)
    # Exact enumeration validates independent-peer factor and stopping cost algebra.
    probability=.3;peer=0.
    for a in [0,1]:
        for b in [0,1]:
            weight=(probability if a else 1-probability)*(probability if b else 1-probability)
            sa=1/probability if a else -1/(1-probability);sb=1/probability if b else -1/(1-probability)
            peer+=weight*.5*(a-b)*(sa-sb)
    assert abs(peer-1.)<1e-12
    C.save(C.DOC/'SCORE_CONTRACT.json',dict(state='PASS',analytic_gradient=analytic.tolist(),finite_difference=finite,
        enumerated_peer_estimator=peer,raw_score_not_clipped_endpoint=True,
        absorbing_boundary_excludes_only_later_draws=True,new_native=0,new_optimizer=0))
    # Full actual fixed-prefix payload and actual one-row means, never invented states.
    q,ao=L.make(p);batches=[];slope_max=0
    for r in pilot_rows:
        guard();assert C.sha(r['path'])==r['sha256'];files.add(r['path'])
        a=RN.Base.C.E.N.S.arrays(r['path']);RN.inspect(p,a,r);b=L.pack(q,a,r,guard);batches.append(b)
        assert b['score_count']==b['objective']['first_recorded_invalid_suffix_index']>0
        V.compare_exact(a,{k:v.copy() for k,v in a.items()})
        bad=dict(a);bad['actions']=bad['actions'].copy();bad['actions'][0,0]+=np.float32(.001)
        try:V.compare_exact(a,bad)
        except AssertionError:pass
        else:raise AssertionError('Typed comparison accepted changed value')
        desc=V.descriptors(a);broken=copy.deepcopy(desc);broken['states']['shape'][0]+=1
        assert broken!=V.descriptors(a)
        n=len(a['states']);slope=fixed=0
        for k,v in a.items():
            if k=='next_states':fixed+=v[0].nbytes
            elif v.ndim and len(v)==n:slope+=v[0].nbytes
            elif k in ['history_poses','history_goals','history_times'] and v.ndim and len(v)==n+1:
                slope+=v[0].nbytes;fixed+=v[0].nbytes
            else:fixed+=v.nbytes
        assert slope<=1536 and fixed<=8192;slope_max=max(slope_max,slope)
    for bad in [{'x':np.asarray([-0.])},{'x':np.asarray([0.],np.float32)},{'x':np.asarray([[0.]])}]:
        try:V.compare_exact({'x':np.asarray([0.])},bad)
        except AssertionError:pass
        else:raise AssertionError('Signed-zero/dtype/shape corruption accepted')
    calls=C.DOC/'PREFLIGHT_CALLS.jsonl';calls.touch(exist_ok=False)
    def event(role):
        def emit(stage,index):
            assert time.time()<min(stop,p['absolute_learning_stop'])
            with calls.open('a') as f:f.write(json.dumps(dict(role=role,phase='preflight_disposable',stage=stage,round=index,pid=os.getpid(),epoch=time.time()))+'\n')
        return emit
    traces=[];joint_hashes=[]
    for role in ['live','shadow','independent']:
        guard();clone,opt=L.make(p)
        trace=L.step(clone,opt,p,batches,event(role),0);assert trace['Actor']==1
        traces.append(trace);joint_hashes.append(A.digest(L.state(clone,opt)))
        if role=='live':candidate=L.export(clone,opt,p,C.OUT/'discarded_preflight_actor.pt.gz',1)
    assert traces[0]==traces[1]==traces[2] and len(set(joint_hashes))==1
    loaded=A.frozen(p,candidate['path']);assert loaded.phash()==candidate['policy_hash']
    saved=L.load(candidate['path']);assert saved['joint_hash']==joint_hashes[0]
    # Hybrid layout/owncarry and new recovery checkpoint loader preflight.
    import tree_actor as Tree
    import hybrid_native as HN
    controls=rows(C.ROOT/'stage/runs/t749_terminal_option_contract/approach4')
    controls=[r for r in controls if not r.get('exact')];assert len(controls)==4
    p['timing_rows']=[dict(id=r['job_id'],path=r['path'],sha256=r['sha256']) for r in controls]
    files.update(r['path'] for r in controls)
    baseline=C.ROOT/'stage/runs/t743_coupled_support/candidate_new174'
    refs={r['job_id']:r for r in rows(baseline) if not r.get('exact')}
    identity=C.ROOT/'stage/experiments/t749_terminal_option_contract/identity_fixture_model.json'
    for r in controls:
        guard();old=refs[r['job_id']];files.add(old['path']);a=RN.Base.C.E.N.S.arrays(old['path'])
        actor=Tree.frozen(p,identity);h=None
        with torch.no_grad():
            for i,x in enumerate(a['states']):
                command,_,h,_=actor.step(torch.tensor(x[None]),h);assert np.array_equal(command[0].numpy(),a['actions'][i])
        fixture=dict(a);fixture.update({k:np.asarray([v[k] for v in actor.tree_tape]) for k in actor.tree_tape[0]})
        row=copy.deepcopy(old);row['request']['model']=str(identity);row['policy_hash']=actor.phash()
        row.update(array_hashes={k:A.digest(v) for k,v in fixture.items()},array_digest=A.digest(fixture))
        HN.inspect(p,fixture,row)
        assert sum(v[0].nbytes for k,v in fixture.items() if v.ndim and len(v)==len(a['states']) and k!='next_states')<=3072
    manifest=C.read(C.ROOT/'stage/experiments/t749_terminal_option_contract/hybrid_model.json');manifest['recovery']=candidate
    hybridpath=C.OUT/'discarded_preflight_hybrid.json';hybridpath.write_text(json.dumps(manifest,separators=(',',':'))+'\n')
    for index,(module,path,job,seed) in enumerate([(RN,candidate['path'],train['jobs'][0],p['round_seeds'][0][0]),(HN,str(hybridpath),target['jobs'][0],None)]):
        guard();folder=C.OUT/f'worker_preflight_{index}';folder.mkdir();wp=dict(p,out=str(folder),native_stop_epoch=min(stop,time.time()+60),max_physics=1000)
        ctx=RN.Base.G.R.M.mp.get_context('spawn');counts=ctx.RawArray('q',8);left,right=ctx.Pipe()
        process=ctx.Process(target=module.worker,args=(right,index,wp,counts));process.start();right.close()
        try:
            assert left.poll(30);assert left.recv()['state']=='READY' and os.sched_getaffinity(process.pid)=={8+index}
            left.send(dict(model=path,job=job,seed=seed,query=False,cancel_probe=True))
            assert left.poll(30);assert left.recv()['state']=='CANCEL_PASS' and sum(counts)==0
            left.send(None);process.join(10);assert process.exitcode==0
        finally:
            if process.is_alive():process.terminate();process.join(5)
            left.close()
    test=C.OUT/'helper_preflight';test.mkdir();(C.DOC/'helper_preflight').mkdir()
    C.save(test/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(test/'status.json',dict(child_pid=None))
    cmd=['systemd-run','--user','--unit=stage-t751-helper-test','--collect','--wait','--pipe','--slice=stage-weekend-20261127.slice',
        '--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M',
        '--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={C.ROOT}',
        '/usr/bin/python3',str(HERE/'run.py'),'helper','preflight']
    result=subprocess.run(cmd,capture_output=True,text=True,timeout=15);assert result.returncode==0,result.stderr
    def bound(job,slope):
        raw=slope*((job['case']['step_cap']+99)//100)+8192
        return raw+raw//4096+raw//16384+65536
    p['single_file_bounds']={j['id']:bound(j,1536) for j in train['jobs']}
    p['job_file_bounds']={j['id']:bound(j,3072) for j in target['jobs']}
    p['fresh_bytes']=p['full_bytes']=max(p['job_file_bounds'].values())
    fresh=16*sum(bound(j,1536) for j in train['jobs'])+sum(bound(j,3072) for j in target['jobs'])
    compact=16*sum(bound(j,19) for j in train['jobs'])+sum(bound(j,19) for j in target['jobs'])
    models=18*p['model_max_bytes'] # sixteen canonical, one disposable, one failure allowance
    structural=fresh+compact+models+p['full_bytes']+12*2**20+1*2**20
    assert structural<p['max_bytes'],(structural,p['max_bytes'])
    outside=C.outside_bytes();assert outside+p['max_bytes']+p['margin_bytes']<p['admission_bytes']
    sourcefiles=files|{str(C.ROOT/'stage/docs/weekend_20261127_29/t750/PAIRED_RESULTS.json'),str(C.ROOT/'stage/docs/weekend_20261127_29/t750/FINAL_CHECK.json')}
    C.save(C.DOC/'REFERENCE_EVIDENCE.json',dict(input_files=sorted(sourcefiles),initial_recovery=p['initial_recovery'],pilot_excluded_from_formal_updates=True))
    budget=dict(state='REAL_THREE_ROLE_PREFLIGHT_AND_WORST_CASE_ADMISSION',science_seconds=5000,audit_seconds=2500,
        physics=12822400,commands=233,command_cap=240,Actor_max_each_role=17,formal_Actor_max_each_role=16,Value=0,
        prepare_reserved_once=600,main_seconds=2700,audit_child_seconds=1800,deploy_seconds=450,deploy_audit_seconds=180,
        final_seconds=180,close_seconds=120,worst_remaining_after_registration=5520,
        full_fresh_raw_upper=fresh,compact_exact_upper=compact,checkpoint_upper=models,full_failure_upper=p['full_bytes'],
        metadata_upper=12*2**20,temporary_disk_upper=1*2**20,structural_upper=structural,own_bytes=p['max_bytes'],outside_bytes=outside,
        admission_bytes=p['admission_bytes'],margin_bytes=p['margin_bytes'],actual_single_payload_slope=slope_max,
        compressed_average_not_used_for_admission=True)
    C.save(C.DOC/'BUDGET_PROPOSAL.json',budget);C.save(C.OUT/'prepared.json',p)
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',management_commands=5,native=0,Actor_each_role=1,Value=0,
        all_three_disposable_actor_and_adam_and_gradient_hashes_exact=True,trace=traces[0],
        pilot_not_used_in_final_policy=True,actual_owncarry_prefix_mean_raw_density_fixture=True,
        original_hybrid_dual_carry_full4_fixture=True,real_updated_single_and_hybrid_checkpoint_loaders=True,
        exact_bitwise_dtype_shape_signedzero_corruption_rejected=True,actual_helper=True,
        elapsed_seconds=time.time()-start))
    print('T751_REAL_THREE_ROLE_PREFLIGHT_PASS',json.dumps(budget),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'PREPARATION_FAILURE_002.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
