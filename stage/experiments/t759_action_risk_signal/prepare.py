"""Zero-native admission of a one-hold owned action and short risk window."""
from pathlib import Path
import copy,gzip,importlib.util,json,os,subprocess,sys,time,traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t759_prepare_control',HERE/'run.py')
C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
sys.path.insert(0,str(HERE));import t759_native as N;import t759_runtime as R
A,K,np,torch=N.A,N.K,N.np,N.torch

def main():
    start=time.time();stop=C.read(C.DOC/'PREPARATION_BOUND.json')['absolute_stop']
    C.previous();C.unit_stopped(C.UNIT);C.unit_stopped('stage-t759-offline-finalizer.service')
    assert start<stop and not C.OUT.exists();C.OUT.mkdir()
    N.Base.G._real_affinity(0,{15});torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    import mujoco
    def forbidden(*a,**k):raise AssertionError('T759 preflight forbids native/optimizer')
    mujoco.mj_step=forbidden;torch.Tensor.backward=forbidden;torch.autograd.grad=forbidden;torch.optim.Adam.step=forbidden
    res_spec=importlib.util.spec_from_file_location('t759_resources',C.ROOT/'stage/experiments/t698_cross_representation_success/t698_resources.py')
    res=importlib.util.module_from_spec(res_spec);res_spec.loader.exec_module(res);res.resources()
    old=C.read(C.ROOT/'stage/experiments/t755_heldout_option_generalization/protocol.json')
    rules=C.read(C.WEEK/'t758/FIXED_CASES.json')['cases'];assert len(rules)==5
    source=C.ROOT/'stage/runs/t755_heldout_option_generalization/normal';assert C.read(source/'audit.json')['state']=='PASS'
    rows=[json.loads(line) for line in gzip.decompress((source/'cases.jsonl.gz').read_bytes()).decode().splitlines()]
    p={k:v for k,v in old.items() if k not in ['inputs','input_manifest','input_stats','_study_data'] and
        (not isinstance(v,(dict,list)) or len(json.dumps(v))<8000)}
    p.update(C.read(C.DOC/'AUTHORIZATION.json'));p.update(layout_rules=old['layout_rules'],stage_cpus=list(range(8,16)),
        worker_log_bytes=65536,worker_count=1,failure_file_bytes=3584*217+65536,compact_bytes=32768,metadata_row_upper=7000,
        per_arm_commands=14,max_commands=64)
    jobs=[];fixtures=[];files={};model=old['models']['normal']
    for rule in rules:
        row=next(r for r in rows if r['job_id']==rule['id'] and not r['exact']);assert C.sha(row['path'])==row['sha256']
        a,_=K.decode(Path(row['path']).read_bytes());point=rule['first'];assert int(a['native_counts'][:point].sum())==rule['switch_ticks']
        for sign in [-1,1]:
            job=copy.deepcopy(next(j for j in old['jobs'] if j['id']==rule['id']))
            job.update(id='T759_'+rule['id']+('_minus' if sign<0 else '_plus'),parent_id=rule['id'],
                diagnostic_first=point,diagnostic_prefix_reference=dict(path=row['path'],sha256=row['sha256']),
                risk_stop_ticks=rule['switch_ticks']+1000,risk_delta=[.05*sign,.05*sign],
                risk_group='train_qualification' if job['layout_id']=='nominal' else 'validation_qualification')
            assert job['risk_stop_ticks']<=21700;jobs.append(job)
        fixtures.append((a,row,rules[len(fixtures)]));files[row['path']]=row['sha256']
    assert len(jobs)==10
    C.save(C.DOC/'FIXED_CASES.json',dict(jobs=jobs,raw_antithetic_delta=[.05,.05],risk_window_ticks=1000,
        owncarry_from_reset=True,normal_continuation=True,locked_before_risk_outcomes=True,no_search=True))
    p.update(jobs=jobs,exact_jobs=copy.deepcopy([jobs[0],jobs[-1]]),models=dict(diagnostic=model),
        case_models={j['id']:model for j in jobs},record_bounds={j['id']:3072*((j['risk_stop_ticks']+99)//100)+65536 for j in jobs})
    p['max_physics']=p['per_arm_physics']=sum(j['risk_stop_ticks'] for j in jobs+p['exact_jobs'])
    structural=sum(p['record_bounds'].values())+2*p['compact_bytes']+p['failure_file_bytes']+2*2**20
    outside=C.used(C.ROOT/'stage/runs')-C.used(C.OUT)
    assert structural<p['max_bytes'] and outside+p['max_bytes']+p['margin_bytes']<p['admission_bytes']
    C.save(C.DOC/'BUDGET.json',dict(own=p['max_bytes'],structural_upper=structural,outside=outside,physics=p['max_physics'],commands=p['max_commands'],
        science_seconds=2400,audit_seconds=600,prepare_upper_once300=True,includes_prior_saved_component_upper60=True,
        full10risk_records_and_single_inflight_failure=True,no_compression_ratio_assumed=True,new_optimizer=0))
    # Original full native controls use the unchanged original inspector. The
    # intervention schema below is explicitly synthetic ownership metadata.
    spec=importlib.util.spec_from_file_location('t759_original_full_control_inspector',C.ROOT/'stage/experiments/t755_heldout_option_generalization/t755_native.py')
    original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    for a,row,rule in fixtures:
        res.resources();assert time.time()<stop
        job=next(j for j in old['jobs'] if j['id']==row['job_id'])
        control=copy.deepcopy(row);control['request']['job']=job;original.inspect(p,a,control)
        point=rule['first'];m=A.frozen(p,model['path']);h=None
        with torch.no_grad():
            for i,x in enumerate(a['states']):
                command,_,h,_=m.step(torch.tensor(x[None]),h)
                assert K.same(command[0].numpy(),a['actions'][i])
        assert m.phash()==model['policy_hash']
        # Schema/inspector green fixture: explicit zero action intervention on
        # an actual original trajectory; no claim of newly executed physics.
        logical={k:v.copy() for k,v in a.items()};logical['ownership'][point]=1
        synthetic_job=copy.deepcopy(next(j for j in jobs if j['parent_id']==rule['id']))
        synthetic_job.update(risk_delta=[0.,0.],risk_stop_ticks=int(a['native_counts'].sum()))
        fixture=copy.deepcopy(control);fixture.update(request=dict(model=model['path'],job=synthetic_job),
            actual_unforced=False,risk_diagnostic=True,original_MDP_native_terminal=True,risk_window_fulfilled=True,
            array_hashes={k:A.digest(v) for k,v in logical.items()},array_digest=A.digest(logical))
        N.inspect(p,logical,fixture)
        bad={k:v.copy() for k,v in logical.items()};bad['actions'][point,0]+=.01
        wrong=copy.deepcopy(fixture);wrong.update(array_hashes={k:A.digest(v) for k,v in bad.items()},array_digest=A.digest(bad))
        try:N.inspect(p,bad,wrong)
        except AssertionError:pass
        else:raise AssertionError('Corrupt owned action accepted')
        blob,_=K.encode(logical);decoded,_=K.decode(blob);R.compare(logical,decoded)
        for delta in [[-.05,-.05],[.05,.05]]:
            forced=np.clip(a['raw_actions'][point]+np.asarray(delta),-1,1).astype(np.float32)
            assert np.isfinite(forced).all() and np.max(abs(forced))<=1
    assert K.selftest()['state']=='PASS'
    folder=C.OUT/'worker_preflight';folder.mkdir();ctx=R.mp.get_context('spawn');counts=ctx.RawArray('q',2)
    pool=R.Pool(dict(p,out=str(folder),native_stop_epoch=stop-5,max_physics=1),counts,lambda:None)
    try:
        for job in jobs:
            values,error=pool.request([dict(model=model['path'],job=job,seed=None,query=False,cancel_probe=True)])
            assert error is None and len(values)==1 and values[0][1]['state']=='CANCEL_PASS' and sum(counts)==0
    finally:pool.close()
    hp=C.OUT/'helper_preflight';hp.mkdir();(C.DOC/'helper_preflight').mkdir()
    C.save(hp/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(hp/'status.json',dict(child_pid=None))
    cmd=['systemd-run','--user','--unit=stage-t759-helper-test','--collect','--wait','--pipe','--slice=stage-weekend-20261127.slice',
        '--property=AllowedCPUs=15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M',
        '--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={C.ROOT}',
        sys.executable,str(HERE/'run.py'),'helper','preflight']
    response=subprocess.run(cmd,capture_output=True,text=True,timeout=15);assert response.returncode==0,response.stderr
    files[model['path']]=model['sha256']
    for f in [C.DOC/'FIXED_CASES.json',C.WEEK/'t758/FIXED_CASES.json',C.WEEK/'t758/POST_FINALIZER_CHECK.json',source/'cases.jsonl.gz',source/'audit.json',
              C.WEEK/'restart_until_sunday/NEXT_COLLISION_LEARNING_PRIMARY_REVIEW.md',C.WEEK/'restart_until_sunday/COLLISION_ACTION_COMPONENT.json']:
        files[str(f)]=C.sha(f)
    p['source_files']=files;C.save(C.OUT/'prepared.json',p);assert time.time()<stop
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',elapsed_seconds=time.time()-start,management_commands=38,
        original5complete_native_control_inspectors_pass=True,synthetic_zero_delta_ownership_fixture_pass=True,
        synthetic_ownership_not_new_forced_native=True,corrupt_owned_action_rejected=True,
        actual10worker_cancels_zero_native=True,actual_helper=True,codec_redgreen=True,new_native=0,new_optimizer=0,new_geometry=0,
        preparation300_includes_prior_saved_component60_once=True))
    print('T759_PREFLIGHT_PASS',flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'PREPARATION_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
