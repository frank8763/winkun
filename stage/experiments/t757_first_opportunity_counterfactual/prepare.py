"""One zero-native contract qualification for the fixed intervention."""
from pathlib import Path
import copy,gzip,importlib.util,json,os,subprocess,sys,time,traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t757_prepare_control',HERE/'run.py')
C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
sys.path.insert(0,str(HERE));import t757_native as N;import t757_runtime as R
A,K,np,torch=N.A,N.K,N.np,N.torch

def main():
    start=time.time();stop=C.read(C.DOC/'PREPARATION_BOUND.json')['absolute_stop']
    C.previous();C.unit_stopped(C.UNIT);C.unit_stopped('stage-t757-offline-finalizer.service')
    assert start<stop and not C.OUT.exists();C.OUT.mkdir()
    N.Base.G._real_affinity(0,{15});torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    import mujoco
    def forbidden(*a,**k):raise AssertionError('Preflight forbids physics/gradient/optimizer')
    mujoco.mj_step=forbidden;torch.Tensor.backward=forbidden;torch.autograd.grad=forbidden;torch.optim.Adam.step=forbidden
    resource=importlib.util.spec_from_file_location('t757_metadata_resources',C.ROOT/'stage/experiments/t698_cross_representation_success/t698_resources.py')
    res=importlib.util.module_from_spec(resource);resource.loader.exec_module(res);res.resources()
    old=C.read(C.ROOT/'stage/experiments/t755_heldout_option_generalization/protocol.json')
    fixed=C.read(C.WEEK/'t756/FIXED_DIAGNOSTIC_CASE.json')['all_eligible_inactive_cases'];assert len(fixed)==1
    selected=fixed[0];job=copy.deepcopy(next(j for j in old['jobs'] if j['id']==selected['id']))
    raw=gzip.decompress((C.ROOT/'stage/runs/t755_heldout_option_generalization/normal/cases.jsonl.gz').read_bytes()).decode().splitlines()
    row=next(json.loads(line) for line in raw if json.loads(line)['job_id']==job['id'] and not json.loads(line)['exact'])
    ref=dict(path=row['path'],sha256=row['sha256']);assert C.sha(ref['path'])==selected['source_sha256']==ref['sha256']
    baseline,_=K.decode(Path(ref['path']).read_bytes());point=selected['first_predicate_index'];assert point==308
    job.update(diagnostic_first=point,diagnostic_prefix_reference=ref)
    p={k:v for k,v in old.items() if k not in ['input_manifest','_study_data','inputs','input_stats'] and
        (not isinstance(v,(dict,list)) or len(json.dumps(v))<8000)}
    p.update(C.read(C.DOC/'AUTHORIZATION.json'));p.update(jobs=[job],exact_jobs=[copy.deepcopy(job)],
        layout_rules=old['layout_rules'],stage_cpus=list(range(8,16)),worker_log_bytes=65536,worker_count=1,
        failure_file_bytes=3584*642+65536,compact_bytes=32768,metadata_row_upper=7000,
        record_bounds={job['id']:3072*642+65536},max_physics=128224,per_arm_physics=128224,per_arm_commands=4,max_commands=24)
    manifest=C.read(old['models']['latched']['path']);manifest.update(architecture=A.ARCH,diagnostic_first=point)
    path=HERE/'diagnostic_model.json';assert not path.exists();C.save(path,manifest)
    q=A.frozen(p,path);p['models']=dict(diagnostic=dict(path=str(path),sha256=C.sha(path),policy_hash=q.phash()))
    assert q.first==point
    structural=p['record_bounds'][job['id']]+p['compact_bytes']+p['failure_file_bytes']+2*2**20
    assert structural<p['max_bytes']
    outside=C.used(C.ROOT/'stage/runs')-C.used(C.OUT);assert outside+p['max_bytes']+p['margin_bytes']<p['admission_bytes']
    C.save(C.DOC/'BUDGET.json',dict(own=p['max_bytes'],structural_upper=structural,outside=outside,
        physics=p['max_physics'],commands=p['max_commands'],science_seconds=2000,audit_seconds=600,
        full_raw_and_complete_single_failure_reserved=True,no_compression_ratio_assumed=True,prepare_upper_once=300,
        new_learning=0,new_geometry=0))
    # Check the complete baseline with the common independent physical
    # inspector; no gate intervention or new trajectory is inferred here.
    control=copy.deepcopy(row);control['request']['job']=job
    N.inspect(p,baseline,control)
    wrong=copy.deepcopy(control);bad={k:v.copy() for k,v in baseline.items()};bad['actions'][0,0]+=.01
    wrong.update(array_hashes={k:A.digest(v) for k,v in bad.items()},array_digest=A.digest(bad))
    try:N.inspect(p,bad,wrong)
    except AssertionError:pass
    else:raise AssertionError('Corrupt control payload accepted')
    q=A.frozen(p,path);h=None
    # Existing baseline observations form an OFF-POLICY loader/carry fixture
    # after the first counterfactual command, never physics evidence.
    with torch.no_grad():
        for i,x in enumerate(baseline['states']):
            res.resources() if i%100==0 else None
            before=np.zeros(64,np.float64) if h is None else h[0,0].numpy().copy()
            command,_,h,_=q.step(torch.tensor(x[None]),h)
            assert K.same(before,baseline['hidden_before'][i])
            assert bool(q.tree_tape[-1]['gate_mode'])==(i>=point)
            if i<point:assert K.same(command[0].numpy(),baseline['actions'][i])
            else:assert K.same(command[0].numpy(),q.tree_tape[-1]['recovery_command'])
    assert q.phash()==p['models']['diagnostic']['policy_hash'] and K.selftest()['state']=='PASS'
    # Reject a mismatched timing declaration rather than shifting to a later
    # state after looking at outcomes.
    wrong=copy.deepcopy(manifest);wrong['diagnostic_first']=point-1;badq=A.Actor(p,wrong);h=None;rejected=False
    with torch.no_grad():
        try:
            for x in baseline['states'][:point]:_,_,h,_=badq.step(torch.tensor(x[None]),h)
        except AssertionError:rejected=True
    assert rejected,'Wrong timing passed original-predicate contract'
    folder=C.OUT/'worker_preflight';folder.mkdir();ctx=R.mp.get_context('spawn');counts=ctx.RawArray('q',2)
    pool=R.Pool(dict(p,out=str(folder),native_stop_epoch=stop-5,max_physics=1),counts,lambda:None)
    try:
        values,error=pool.request([dict(model=str(path),job=job,seed=None,query=False,cancel_probe=True)])
        assert error is None and len(values)==1 and values[0][1]['state']=='CANCEL_PASS' and sum(counts)==0
    finally:pool.close()
    hp=C.OUT/'helper_preflight';hp.mkdir();(C.DOC/'helper_preflight').mkdir()
    C.save(hp/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(hp/'status.json',dict(child_pid=None))
    cmd=['systemd-run','--user','--unit=stage-t757-helper-test','--collect','--wait','--pipe','--slice=stage-weekend-20261127.slice',
        '--property=AllowedCPUs=15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M',
        '--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={C.ROOT}',
        sys.executable,str(HERE/'run.py'),'helper','preflight']
    response=subprocess.run(cmd,capture_output=True,text=True,timeout=15);assert response.returncode==0,response.stderr
    files={str(path):C.sha(path),ref['path']:ref['sha256']}
    for m in ['normal','recovery','geometry']:files[manifest[m]['path']]=manifest[m]['sha256']
    for f in [C.WEEK/'t756/FIXED_DIAGNOSTIC_CASE.json',C.WEEK/'t756/FINAL_CHECK.json',C.WEEK/'t756/PRIMARY_REVIEW.md',
              C.ROOT/'stage/runs/t756_option_coverage_diagnosis/analysis.json',C.ROOT/'stage/runs/t755_heldout_option_generalization/normal/audit.json']:
        files[str(f)]=C.sha(f)
    p['source_files']=files;C.save(C.OUT/'prepared.json',p)
    assert time.time()<stop
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',elapsed_seconds=time.time()-start,management_commands=12,
        whole_control_payload_inspector_pass=True,corrupt_payload_and_wrong_timing_rejected=True,
        original_prefix_owncarry_actions_equal=True,after_switch_fixture_is_offpolicy_not_native=True,
        own_recovery_command_selected_after_fixed_point=True,real_worker_cancel_zero_native=True,actual_helper=True,
        new_native=0,optimizer=0,new_geometry=0))
    print('T757_PREFLIGHT_PASS',flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'PREPARATION_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
