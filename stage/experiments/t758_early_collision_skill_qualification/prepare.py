"""Lock all five distinct collision interventions before new native outcomes."""
from pathlib import Path
import copy,gzip,importlib.util,json,os,subprocess,sys,time,traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t758_prepare_control',HERE/'run.py')
C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
sys.path.insert(0,str(HERE));import t758_native as N;import t758_runtime as R
A,K,np,torch=N.A,N.K,N.np,N.torch

def main():
    start=time.time();stop=C.read(C.DOC/'PREPARATION_BOUND.json')['absolute_stop']
    C.previous();C.unit_stopped(C.UNIT);C.unit_stopped('stage-t758-offline-finalizer.service')
    assert start<stop and not C.OUT.exists();C.OUT.mkdir()
    N.Base.G._real_affinity(0,{15});torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    import mujoco
    def forbidden(*a,**k):raise AssertionError('T758 preflight forbids native/optimizer')
    mujoco.mj_step=forbidden;torch.Tensor.backward=forbidden;torch.autograd.grad=forbidden;torch.optim.Adam.step=forbidden
    spec=importlib.util.spec_from_file_location('t758_resources',C.ROOT/'stage/experiments/t698_cross_representation_success/t698_resources.py')
    res=importlib.util.module_from_spec(spec);spec.loader.exec_module(res);res.resources()
    old=C.read(C.ROOT/'stage/experiments/t755_heldout_option_generalization/protocol.json')
    source=C.ROOT/'stage/runs/t755_heldout_option_generalization/normal'
    assert C.read(source/'audit.json')['state']=='PASS'
    rows=[json.loads(line) for line in gzip.decompress((source/'cases.jsonl.gz').read_bytes()).decode().splitlines()]
    rows=[r for r in rows if not r['exact'] and r['collision']];assert len(rows)==5
    expected=set(C.read(C.WEEK/'t756/FIXED_DIAGNOSTIC_CASE.json')['excluded_no_predicate']);assert {r['job_id'] for r in rows}==expected
    p={k:v for k,v in old.items() if k not in ['inputs','input_manifest','input_stats','_study_data'] and
        (not isinstance(v,(dict,list)) or len(json.dumps(v))<8000)}
    p.update(C.read(C.DOC/'AUTHORIZATION.json'));p.update(layout_rules=old['layout_rules'],stage_cpus=list(range(8,16)),
        worker_log_bytes=65536,worker_count=1,failure_file_bytes=3584*642+65536,compact_bytes=32768,metadata_row_upper=7000,
        max_physics=448784,per_arm_physics=448784,per_arm_commands=9,max_commands=48)
    jobs=[];fixtures=[];rules=[];files={}
    for r in rows:
        assert C.sha(r['path'])==r['sha256'];a,_=K.decode(Path(r['path']).read_bytes())
        before=np.r_[0,np.cumsum(a['native_counts'][:-1])];terminal=int(a['native_counts'].sum());eligible=np.where(before<=terminal-500)[0]
        assert len(eligible);point=int(eligible[-1]);assert point>0 and not (np.abs(a['poses'][:point+1,:2])>7).any()
        job=copy.deepcopy(next(j for j in old['jobs'] if j['id']==r['job_id']))
        job.update(diagnostic_first=point,diagnostic_prefix_reference=dict(path=r['path'],sha256=r['sha256']))
        jobs.append(job);fixtures.append((a,r));files[r['path']]=r['sha256']
        rules.append(dict(id=job['id'],first=point,terminal_ticks=terminal,switch_ticks=int(before[point]),
            retrospective_lead_seconds=float((terminal-before[point])*.002),source_sha256=r['sha256']))
    C.save(C.DOC/'FIXED_CASES.json',dict(state='FIXED_BEFORE_ALL_NEW_NATIVE',cases=rules,all_five=True,
        oracle_not_deployment=True,rule='latest recorded decision with before_ticks <= terminal_ticks-500',no_replacements=True))
    p.update(jobs=jobs,exact_jobs=copy.deepcopy([jobs[0],jobs[-1]]),record_bounds={j['id']:3072*642+65536 for j in jobs})
    manifests={}
    for i,j in enumerate(jobs):
        manifest=C.read(old['models']['latched']['path']);manifest.update(architecture=A.ARCH,diagnostic_first=j['diagnostic_first'])
        path=HERE/f'diagnostic_{i}.json';assert not path.exists();C.save(path,manifest);q=A.frozen(p,path)
        manifests[j['id']]=dict(path=str(path),sha256=C.sha(path),policy_hash=q.phash());files[str(path)]=C.sha(path)
        for name in ['normal','recovery','geometry']:files[manifest[name]['path']]=manifest[name]['sha256']
    p['case_models']=manifests;p['models']=dict(diagnostic=manifests[jobs[0]['id']])
    structural=sum(p['record_bounds'].values())+2*p['compact_bytes']+p['failure_file_bytes']+2*2**20
    outside=C.used(C.ROOT/'stage/runs')-C.used(C.OUT)
    assert structural<p['max_bytes'] and outside+p['max_bytes']+p['margin_bytes']<p['admission_bytes']
    C.save(C.DOC/'BUDGET.json',dict(own=p['max_bytes'],structural_upper=structural,outside=outside,
        physics=p['max_physics'],commands=p['max_commands'],science_seconds=2400,audit_seconds=600,
        full_raw_all_five_and_single_inflight_failure_reserved=True,no_compression_ratio_assumed=True,
        preparation_upper_once=300,new_learning=0,new_geometry=0))
    forwards=0
    for job,(a,row) in zip(jobs,fixtures):
        assert time.time()<stop;res.resources();point=job['diagnostic_first'];m=manifests[job['id']]
        control=copy.deepcopy(row);control['request']['job']=job
        N.inspect(p,a,control);forwards+=len(a['states'])
        wrong=copy.deepcopy(control);bad={k:v.copy() for k,v in a.items()};bad['actions'][0,0]+=.01
        wrong.update(array_hashes={k:A.digest(v) for k,v in bad.items()},array_digest=A.digest(bad))
        try:N.inspect(p,bad,wrong)
        except AssertionError:pass
        else:raise AssertionError('Corrupt actual control accepted')
        q=A.frozen(p,m['path']);h=None
        with torch.no_grad():
            for i,x in enumerate(a['states']):
                before=np.zeros(64,np.float64) if h is None else h[0,0].numpy().copy()
                command,_,h,_=q.step(torch.tensor(x[None]),h);forwards+=1
                assert K.same(before,a['hidden_before'][i])
                assert bool(q.tree_tape[-1]['gate_mode'])==(i>=point)
                if i<point:assert K.same(command[0].numpy(),a['actions'][i])
                else:assert K.same(command[0].numpy(),q.tree_tape[-1]['recovery_command'])
        assert q.phash()==m['policy_hash']
    # Synthetic mismatch fixture: an unapproved support-active switch is
    # rejected even if a caller supplies a nominal index.
    x=np.zeros(120,np.float32);x[48]=1.;features=np.zeros(184,np.float64)
    gate=A.Gate(np.zeros((3,184),np.float64),np.ones(3,np.float32),0)
    try:gate.update(x,features)
    except AssertionError:pass
    else:raise AssertionError('Unsupported timing contract accepted')
    assert K.selftest()['state']=='PASS'
    folder=C.OUT/'worker_preflight';folder.mkdir();ctx=R.mp.get_context('spawn');counts=ctx.RawArray('q',2)
    pool=R.Pool(dict(p,out=str(folder),native_stop_epoch=stop-5,max_physics=1),counts,lambda:None)
    try:
        for job in jobs:
            values,error=pool.request([dict(model=manifests[job['id']]['path'],job=job,seed=None,query=False,cancel_probe=True)])
            assert error is None and len(values)==1 and values[0][1]['state']=='CANCEL_PASS' and sum(counts)==0
    finally:pool.close()
    hp=C.OUT/'helper_preflight';hp.mkdir();(C.DOC/'helper_preflight').mkdir()
    C.save(hp/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(hp/'status.json',dict(child_pid=None))
    cmd=['systemd-run','--user','--unit=stage-t758-helper-test','--collect','--wait','--pipe','--slice=stage-weekend-20261127.slice',
        '--property=AllowedCPUs=15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M',
        '--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={C.ROOT}',
        sys.executable,str(HERE/'run.py'),'helper','preflight']
    response=subprocess.run(cmd,capture_output=True,text=True,timeout=15);assert response.returncode==0,response.stderr
    for f in [C.DOC/'FIXED_CASES.json',C.WEEK/'t756/FIXED_DIAGNOSTIC_CASE.json',C.WEEK/'t756/PRIMARY_REVIEW.md',
              C.WEEK/'t757/POST_FINALIZER_CHECK.json',C.WEEK/'t757/VERIFIED_FINDINGS.md',source/'cases.jsonl.gz',source/'audit.json']:
        files[str(f)]=C.sha(f)
    p['source_files']=files;C.save(C.OUT/'prepared.json',p);assert time.time()<stop
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',elapsed_seconds=time.time()-start,management_commands=24,
        all5full_control_payloads_and_owncarry_checked=True,all5actual_workers_cancelled_before_native=True,
        after_switch_loader_fixtures_are_offpolicy_not_native=True,valid_fixture_actor_step_calls=forwards,neural_branch_calls_upper=2*(forwards+5),
        same_frozen_weights_all5=True,zero_native=0,optimizer=0,new_geometry=0,actual_helper=True,corrupt_payload_rejected=True))
    print('T758_PREFLIGHT_PASS',flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'PREPARATION_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
