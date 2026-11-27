"""Zero-update full remaining-panel and both real loader preflight."""
from pathlib import Path
import importlib.util, sys, json, gzip, copy, time, os, subprocess, traceback
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
s=importlib.util.spec_from_file_location('t752_prepare_controller',HERE/'run.py')
C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
import t752_hybrid_native as RN
import t752_tree_actor as Tree
np,torch=Tree.np,Tree.torch


def rows(folder):return [json.loads(x) for x in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines()]
def safe(r):return bool(r['complete'] and r['success'] and not r['collision'] and ('fullfield_start_pose' not in r['request']['job'] or not r.get('field_boundary',False)))


def main():
    start=time.time();stop=start+540;C.old_stopped();C.unit_stopped(C.UNIT)
    assert not C.OUT.exists();C.OUT.mkdir();C.save(C.DOC/'PREPARATION_BOUND.json',dict(start_epoch=start,absolute_preparation_stop=stop))
    RN.Base.G._real_affinity(0,{15});torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    import mujoco
    def forbidden(*a,**k):raise AssertionError('T752 preflight forbids all native/gradients/optimizer')
    mujoco.mj_step=forbidden;torch.Tensor.backward=forbidden;torch.autograd.grad=forbidden;torch.optim.Adam.step=forbidden
    assert Path(Tree.__file__).resolve()==HERE/'t752_tree_actor.py' and Path(RN.__file__).resolve()==HERE/'t752_hybrid_native.py'
    p=C.read(C.ROOT/'stage/runs/t747_rl_tree_pilot/protocol.json');p.update(C.read(p['_study_data']['path']))
    for k in ['inputs','input_stats','_input_manifest','_study_data','schedule']:p.pop(k,None)
    alljobs=p['panels']['pilot18']['jobs'];assert len(alljobs)==18
    p.update(C.read(C.DOC/'AUTHORIZATION.json'));p.update(id='T752_RECOVERY_RETENTION18',child_bytes=64*2**20,
        raw_sigma=[.05,.05],max_Actor_Adam_each=0,max_Value_Adam_each=0,compact_bytes=128*2**10)
    source4={};models={};files=set()
    for name,root,doc in [('parent',C.ROOT/'stage/runs/t749_terminal_option_contract/approach4',C.ROOT/'stage/docs/weekend_20261127_29/t749'),
                          ('candidate',C.ROOT/'stage/runs/t751_committed_recovery_rl/deploy4',C.ROOT/'stage/docs/weekend_20261127_29/t751')]:
        assert C.read(root/'audit.json')['state']=='PASS' and C.read(doc/'FINAL_CHECK.json')['state']=='VERIFIED_COMPLETE_ALL_STOPPED'
        summary=C.read(root/'summary.json');rr=[r for r in rows(root) if not r.get('exact')];assert len(rr)==4
        model=summary['model'];assert C.sha(model['path'])==model['sha256']
        actor=Tree.frozen(p,model['path']);assert actor.phash()==model['policy_hash']
        models[name]=model;source4[name]=rr
        files.update({model['path'],str(root/'summary.json'),str(root/'audit.json'),str(root/'cases.jsonl.gz'),str(doc/'FINAL_CHECK.json'),*(r['path'] for r in rr)})
    assert {r['job_id'] for r in source4['parent']}=={r['job_id'] for r in source4['candidate']}
    excluded={r['job_id'] for r in source4['candidate']};jobs=[copy.deepcopy(j) for j in alljobs if j['id'] not in excluded]
    assert len(jobs)==14 and not excluded & {j['id'] for j in jobs}
    p.update(evaluation_model=models['candidate'],models=models,source4=source4,
        full18_ids=[j['id'] for j in alljobs],prior_training12_ids=p['training_ids'],prior_development6_ids=p['validation_ids'])
    p['panels']={name+'14':dict(jobs=copy.deepcopy(jobs),exact_jobs=copy.deepcopy(jobs),evaluation_model=model) for name,model in models.items()}
    source=C.ROOT/'stage/runs/t743_coupled_support/candidate_new174'
    assert C.read(source/'audit.json')['state']=='PASS'
    by={r['job_id']:r for r in rows(source) if not r.get('exact')}
    baseline=[by[j['id']] for j in alljobs];assert sum(safe(r) for r in baseline)==14
    refs=[by[j['id']] for j in jobs];assert all(safe(r) for r in refs)
    p['baseline18_rows']=baseline;p['timing_rows']=[dict(id=r['job_id'],path=r['path'],sha256=r['sha256']) for r in refs]
    for panel in p['panels'].values():panel['baseline_rows']=refs
    files.update({str(source/'summary.json'),str(source/'audit.json'),str(source/'cases.jsonl.gz'),*(r['path'] for r in baseline)})
    def bound(j,slope):
        raw=slope*((j['case']['step_cap']+99)//100)+8192
        return raw+raw//4096+raw//16384+65536
    p['job_file_bounds']={j['id']:bound(j,3072) for j in jobs}
    p['fresh_bytes']=p['full_bytes']=max(p['job_file_bounds'].values())
    raw=2*sum(bound(j,3072) for j in jobs);compact=2*sum(bound(j,19) for j in jobs)
    structural=raw+compact+7*p['full_bytes']+10*2**20+1*2**20
    assert structural<p['max_bytes'],(structural,p['max_bytes'])
    outside=C.outside_bytes();assert outside+p['max_bytes']+p['margin_bytes']<p['admission_bytes']
    identity=C.ROOT/'stage/experiments/t749_terminal_option_contract/identity_fixture_model.json';files.add(str(identity))
    forwards=0;fixture=fixture_row=None;slope_max=0
    for r in refs:
        assert time.time()<stop;C.C.resources();assert C.sha(r['path'])==r['sha256']
        a=RN.Base.C.E.N.S.arrays(r['path']);q=Tree.frozen(p,identity);h=None
        with torch.no_grad():
            for i,x in enumerate(a['states']):
                action,_,h,_=q.step(torch.tensor(x[None]),h);forwards+=2
                assert np.array_equal(action[0].numpy(),a['actions'][i])
                for k,v in q.tape[-1].items():assert np.array_equal(np.asarray(v),a[k][i])
        fixture=dict(a);fixture.update({k:np.asarray([v[k] for v in q.tree_tape]) for k in q.tree_tape[0]})
        fixture_row=copy.deepcopy(r);fixture_row['request']['model']=str(identity)
        fixture_row['policy_hash']=q.phash();fixture_row['loaded_model_sha256']=C.sha(identity)
        fixture_row.update(array_hashes={k:Tree.digest(v) for k,v in fixture.items()},array_digest=Tree.digest(fixture))
        RN.inspect(p,fixture,fixture_row);forwards+=2*len(a['states'])
        n=len(a['states']);slope=fixed=0
        for k,v in fixture.items():
            if k=='next_states':fixed+=v[0].nbytes
            elif v.ndim and len(v)==n:slope+=v[0].nbytes
            elif k in ['history_poses','history_goals','history_times'] and v.ndim and len(v)==n+1:
                slope+=v[0].nbytes;fixed+=v[0].nbytes
            else:fixed+=v.nbytes
        assert slope<=3072 and fixed<=8192;slope_max=max(slope_max,slope)
    for key in ['recovery_hidden_before','tree_mode','rewards']:
        bad=dict(fixture);bad[key]=bad[key].copy();bad[key].reshape(-1)[0]+=.001 if bad[key].dtype.kind=='f' else 1
        wrong=copy.deepcopy(fixture_row);wrong.update(array_hashes={k:Tree.digest(v) for k,v in bad.items()},array_digest=Tree.digest(bad))
        try:RN.inspect(p,bad,wrong)
        except AssertionError:pass
        else:raise AssertionError('Corrupt causal payload accepted: '+key)
    folder=C.OUT/'worker_preflight';folder.mkdir();wp=dict(p,out=str(folder),native_stop_epoch=min(stop,time.time()+90),max_physics=1000)
    ctx=RN.Base.G.R.M.mp.get_context('spawn');counts=ctx.RawArray('q',8);left,right=ctx.Pipe();child=ctx.Process(target=RN.worker,args=(right,0,wp,counts));child.start();right.close()
    try:
        assert left.poll(30);assert left.recv()['state']=='READY' and os.sched_getaffinity(child.pid)=={8}
        for model in models.values():
            left.send(dict(model=model['path'],job=jobs[0],seed=None,query=False,cancel_probe=True))
            assert left.poll(30);assert left.recv()['state']=='CANCEL_PASS' and sum(counts)==0
        left.send(None);child.join(10);assert child.exitcode==0
    finally:
        if child.is_alive():child.terminate();child.join(5)
        left.close()
    test=C.OUT/'helper_preflight';test.mkdir();(C.DOC/'helper_preflight').mkdir()
    C.save(test/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(test/'status.json',dict(child_pid=None))
    cmd=['systemd-run','--user','--unit=stage-t752-helper-test','--collect','--wait','--pipe','--slice=stage-weekend-20261127.slice',
        '--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M',
        '--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={C.ROOT}',
        '/usr/bin/python3',str(HERE/'run.py'),'helper','preflight']
    result=subprocess.run(cmd,capture_output=True,text=True,timeout=15);assert result.returncode==0,result.stderr
    C.save(C.DOC/'REFERENCE_EVIDENCE.json',dict(input_files=sorted(files),models=models,source4=source4,original14_ids=[j['id'] for j in jobs],no_four_duplicate_native=True))
    budget=dict(state='TWO_FROZEN_MATCHED_UNEXECUTED_REMAINDER',physics=2231864,commands=88,command_cap=96,
        science_seconds=2400,audit_seconds=900,prepare_reserved_once=300,main_each=650,audit_each=240,close_each=60,final_seconds=120,
        fresh_full_upper=raw,compact_exact_upper=compact,failure_upper=7*p['full_bytes'],metadata_upper=10*2**20,
        structural_upper=structural,own_bytes=p['max_bytes'],outside_bytes=outside,margin_bytes=p['margin_bytes'],admission_bytes=p['admission_bytes'],
        actual_payload_slope=slope_max,Actor=0,Value=0,optimizer=0,new_RL=0)
    C.save(C.DOC/'BUDGET_PROPOSAL.json',budget);C.save(C.OUT/'prepared.json',p)
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',management_commands=4,all14_normal_identity_dual_owncarry_payload=True,
        both_actual_trained_and_parent_hybrid_loaders=True,corrupt_owncarry_tree_reward_rejected=True,actual_helper=True,
        source4_same_policies_reused_only=True,policy_forward_steps=forwards,native=0,optimizer=0,elapsed_seconds=time.time()-start))
    print('T752_ZERO_UPDATE_PREFLIGHT_PASS',json.dumps(budget),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'PREPARATION_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
