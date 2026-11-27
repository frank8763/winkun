"""One bounded zero-native dual-policy and gate preflight, never an update."""
from pathlib import Path
import importlib.util,sys,json,gzip,time,copy,os,subprocess,traceback,shutil
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('t749_prepare_controller',HERE/'run.py')
C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)
import tree_actor as A
import acquisition_native as RN
torch,np=A.torch,A.np


def main():
    started=time.time();deadline=started+540
    C.old_stopped();C.unit_stopped(C.UNIT)
    assert not C.OUT.exists();C.OUT.mkdir()
    RN.Base.G._real_affinity(0,{15});torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    import mujoco
    def forbidden(*a,**kw):raise AssertionError('T749 preflight forbids native/gradients/optimizer')
    mujoco.mj_step=forbidden;torch.Tensor.backward=forbidden;torch.autograd.grad=forbidden;torch.optim.Adam.step=forbidden
    C.save(C.DOC/'GATE_CONTRACT.json',A.gate_contract())
    p=C.read(C.ROOT/'stage/runs/t747_rl_tree_pilot/protocol.json');p.update(C.read(p['_study_data']['path']))
    for k in ['inputs','input_stats','_input_manifest','_study_data','schedule']:p.pop(k,None)
    original_train=set(p['training_ids']);original_dev=set(p['validation_ids'])
    diagnosis=C.read(C.DOC/'TIMING_DIAGNOSIS.json');ids=[x['id'] for x in diagnosis['rows']]
    assert len(ids)==len(set(ids))==4
    p['timing_rows']=diagnosis['rows']
    p['training_ids']=[i for i in ids if i in original_train];p['validation_ids']=[i for i in ids if i in original_dev]
    by={j['id']:j for j in p['panels']['pilot18']['jobs']}
    jobs=[copy.deepcopy(by[i]) for i in ids]
    p.update(id='T749_TERMINAL_OPTION_CONTRACT',new_learning=False,new_learning_window_authorized=False,
             absolute_learning_stop=0,absolute_native_stop=deadline,absolute_all_stop=deadline,
             max_bytes=32*2**20,child_bytes=24*2**20,admission_bytes=int(9.95*2**30),margin_bytes=128*2**20,
             new_science_seconds=1000,new_audit_seconds=300,tree_configuration=A.CONFIG,
             authorized_physics=512896,authorized_commands=32,raw_sigma=[.05,.05])
    description=C.read(C.ROOT/'stage/docs/day_20261127/rl_tree_navigation/PREPARATION.json')
    manifest=dict(architecture=A.ARCH,normal=description['models']['normal'],recovery=description['models']['recovery_candidate'],raw_sigma=[.05,.05],tree=A.CONFIG)
    main_manifest=HERE/'hybrid_model.json';main_manifest.write_text(json.dumps(manifest,separators=(',',':'))+'\n')
    identity=copy.deepcopy(manifest);identity['recovery']=copy.deepcopy(identity['normal'])
    identity_path=HERE/'identity_fixture_model.json';identity_path.write_text(json.dumps(identity,separators=(',',':'))+'\n')
    q=A.frozen(p,main_manifest);p['evaluation_model']=dict(path=str(main_manifest),sha256=C.sha(main_manifest),bytes=main_manifest.stat().st_size,policy_hash=q.phash(),joint_hash=A.digest(dict(normal=q.normal.state_dict(),recovery=q.recovery.state_dict())))
    deployment=sum(x.numel()*x.element_size() for model in [q.normal,q.recovery] for x in model.state_dict().values());del q
    files={str(main_manifest),str(identity_path),*(v['path'] for v in description['models'].values())}
    folder=C.ROOT/'stage/runs/t743_coupled_support/candidate_new174'
    summary=C.read(folder/'summary.json');assert summary['state']=='COMPLETE' and C.read(folder/'audit.json')['state']=='PASS'
    files.update(str(folder/x) for x in ['summary.json','audit.json','cases.jsonl.gz'])
    rr=[json.loads(x) for x in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines()]
    refs={x['job_id']:x for x in rr if not x.get('exact')};refs={i:refs[i] for i in ids}
    assert set(refs)==set(ids)
    safe=lambda x:bool(x['complete'] and x['success'] and not x['collision'] and ('fullfield_start_pose' not in x['request']['job'] or not x.get('field_boundary',False)))
    assert sum(safe(x) for x in refs.values())==0 and not any(x['collision'] for x in refs.values())
    p['panels']=dict(target4=dict(jobs=jobs,exact_jobs=copy.deepcopy(jobs),baseline_rows=list(refs.values())))
    forwards=0;fixture=None;fixture_row=None;max_slope=0
    for i in ids:
        assert time.time()<deadline;C.C.resources();row=refs[i];files.add(row['path']);assert C.sha(row['path'])==row['sha256']
        a=RN.Base.C.E.N.S.arrays(row['path']);q=A.frozen(p,identity_path);h=None
        with torch.no_grad():
            for k,x in enumerate(a['states']):
                command,_,h,_=q.step(torch.tensor(x[None]),h);forwards+=2
                assert np.array_equal(command[0].numpy(),a['actions'][k])
                for key,v in q.tape[-1].items():assert np.array_equal(np.asarray(v),a[key][k])
        fixture=dict(a);fixture.update({key:np.asarray([x[key] for x in q.tree_tape]) for key in q.tree_tape[0]})
        fixture_row=copy.deepcopy(row);fixture_row['request']['model']=str(identity_path);fixture_row['policy_hash']=q.phash()
        fixture_row['array_hashes']={k:A.digest(v) for k,v in fixture.items()};fixture_row['array_digest']=A.digest(fixture)
        RN.inspect(p,fixture,fixture_row);forwards+=2*len(a['states'])
        # Packed payload stores only the final next-state, preserving all other arrays.
        n=len(a['states']);slope=0;fixed=0
        for key,value in fixture.items():
            if key=='next_states':fixed+=value[0].nbytes;continue
            if value.ndim and len(value)==n:slope+=value[0].nbytes
            elif key in ['history_poses','history_goals','history_times'] and value.ndim and len(value)==n+1:
                slope+=value[0].nbytes;fixed+=value[0].nbytes
            else:fixed+=value.nbytes
        assert slope<=3072 and fixed<=8192,(slope,fixed)
        max_slope=max(max_slope,slope)
    def corrupted(key):
        bad=dict(fixture);bad[key]=bad[key].copy();bad[key].reshape(-1)[0]+=.001 if bad[key].dtype.kind=='f' else 1
        wrong=copy.deepcopy(fixture_row);wrong['array_hashes']={k:A.digest(v) for k,v in bad.items()};wrong['array_digest']=A.digest(bad)
        try:RN.inspect(p,bad,wrong)
        except AssertionError:return
        raise AssertionError('Causal corrupted payload accepted: '+key)
    for key in ['recovery_hidden_before','tree_mode','rewards']:corrupted(key)
    folder=C.OUT/'worker_preflight';folder.mkdir()
    wp=dict(p,out=str(folder),native_stop_epoch=deadline,max_physics=1000,contract_probe=True)
    ctx=RN.Base.G.R.M.mp.get_context('spawn');counts=ctx.RawArray('q',8);left,right=ctx.Pipe();child=ctx.Process(target=RN.worker,args=(right,0,wp,counts));child.start();right.close()
    try:
        assert left.poll(30);assert left.recv()['state']=='READY' and os.sched_getaffinity(child.pid)=={8}
        left.send(dict(model=str(main_manifest),job=jobs[0],seed=None,query=False,cancel_probe=True))
        assert left.poll(30);assert left.recv()['state']=='CANCEL_PASS' and sum(counts)==0
        left.send(None);child.join(10);assert child.exitcode==0
    finally:
        if child.is_alive():child.terminate();child.join(5)
        left.close()
    test=C.OUT/'helper_preflight';test.mkdir();(C.DOC/'helper_preflight').mkdir()
    C.save(test/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(test/'status.json',dict(child_pid=None))
    args=['systemd-run','--user','--unit=stage-t749-helper-test','--collect','--wait','--pipe','--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M','--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={C.ROOT}','/usr/bin/python3',str(HERE/'run.py'),'helper','preflight']
    v=subprocess.run(args,capture_output=True,text=True,timeout=15);assert v.returncode==0,v.stderr
    def bound(job):
        raw=3072*((job['case']['step_cap']+99)//100)+8192
        return raw+raw//4096+raw//16384+65536
    p['job_file_bounds']={j['id']:bound(j) for j in jobs}
    p['fresh_bytes']=p['full_bytes']=max(p['job_file_bounds'].values())
    raw=sum(bound(j) for j in jobs+jobs);assert raw+12*2**20<p['max_bytes']
    outside=C.outside_bytes();assert outside+p['max_bytes']+p['margin_bytes']<p['admission_bytes']
    assert shutil.disk_usage(C.ROOT).free>40*2**30
    C.save(C.DOC/'REFERENCE_EVIDENCE.json',dict(rows=list(refs.values()),safe_ids=sorted(i for i,v in refs.items() if safe(v)),normal=manifest['normal'],recovery=manifest['recovery'],input_files=sorted(files),baseline_not_repeated=True))
    budget=dict(state='BOUNDED_NEW_ZERO_LEARNING_PILOT',physics=512896,commands=25,command_cap=32,science_seconds=1000,audit_seconds=300,main_seconds=450,audit_child_seconds=150,prepare_reserved_once=300,close_seconds=60,final_seconds=90,worst_seconds=1050,raw_upper=raw,structural_upper=raw+12*2**20,own_bytes=p['max_bytes'],admission_bytes=p['admission_bytes'],outside_bytes=outside,margin_bytes=p['margin_bytes'],deployment_tensor_bytes_without_dedup=deployment,raw_per_decision_max_seen=max_slope,Actor=0,Value=0,optimizer=0,new_RL=0)
    C.save(C.DOC/'BUDGET_PROPOSAL.json',budget);C.save(C.OUT/'prepared.json',p)
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',management_commands=3,full4_identity_dual_owncarry_action_fixture=True,causal_gate_contract=True,corrupt_dual_carry_tree_reward_rejected=True,real_two_policy_worker_cancel=True,helper_cgroup=True,deployment_range_time_contract=True,new_policy_step_calls=A.POLICY_STEP_CALLS+2,Actor_updates=0,Value_updates=0,optimizer=0,native=0,elapsed_seconds=time.time()-started))
    print('T749_ZERO_LEARNING_PREFLIGHT_PASS',json.dumps(budget),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'PREPARATION_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
