"""New termination-rule preflight, fixed geometry/weights reused,0native."""
from pathlib import Path
import copy,gzip,importlib.util,json,os,subprocess,sys,time,traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t762_prepare_controller',HERE/'run.py');C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
sys.path.insert(0,str(HERE));import t762_native as N;import t762_runtime as R;import t762_actor as A
K,np,torch=N.K,N.np,N.torch

def main():
    start=time.time();stop=C.read(C.DOC/'PREPARATION_BOUND.json')['absolute_stop'];assert start<stop
    C.previous();assert not (C.OUT/'protocol.json').exists() and not (C.DOC/'PREFLIGHT.json').exists()
    N.Base.G._real_affinity(0,{15});torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    resource=C.__dict__.get('resource');spec=importlib.util.spec_from_file_location('t762_resources_metadata',C.ROOT/'stage/experiments/t698_cross_representation_success/t698_resources.py');resource=importlib.util.module_from_spec(spec);spec.loader.exec_module(resource);resource.resources()
    import mujoco
    def forbidden(*a,**k):raise AssertionError('T762 preflight0native/grad/optimizer')
    mujoco.mj_step=forbidden;torch.Tensor.backward=forbidden;torch.autograd.grad=forbidden;torch.optim.Adam.step=forbidden
    old=C.read(C.ROOT/'stage/runs/t761_shared_native_transfer/protocol.json');old.update(C.read(old['_study_data']['path']))
    p={k:v for k,v in old.items() if k not in ['inputs','input_manifest','_study_data','input_stats','models']}
    p.update(C.read(C.DOC/'AUTHORIZATION.json'));ref=old['models']['latched'];policy=A.digest(dict(architecture=A.ARCH,unmodified_latched_parent=ref['policy_hash'],termination='instantaneous_eligibility_mask',unique_tensor_bytes=2945672))
    manifest=dict(architecture=A.ARCH,integration='instantaneous',base_pack=ref,policy_hash=policy,new_learning=0,new_tensors=0)
    path=HERE/'mask_model.json';assert not path.exists();C.save(path,manifest)
    p.update(models=dict(mask=dict(path=str(path),sha256=C.sha(path),policy_hash=policy)),immutable_base_pack=ref,
        max_physics=320560,per_arm_physics=320560,per_arm_commands=9,max_commands=40,
        jobs=copy.deepcopy(old['jobs']),exact_jobs=copy.deepcopy(old['exact_jobs']))
    assert p['jobs']==old['jobs'] and len(p['jobs'])==4 and len(p['exact_jobs'])==1
    C.save(C.DOC/'FIXED_PANEL_REUSE.json',dict(state='ALL_FOUR_T761_CONSUMED_CASES_NO_REPLACEMENT',prior_protocol=str(C.ROOT/'stage/runs/t761_shared_native_transfer/protocol.json'),prior_protocol_sha256=C.sha(C.ROOT/'stage/runs/t761_shared_native_transfer/protocol.json'),job_hashes=[R.job_hash(j) for j in p['jobs']],adaptive_after_results=True,new_holdout=False))
    full=sum(p['record_bounds'].values());exact=32768;failure=p['failure_file_bytes'];meta=3*2**20;bound=full+exact+failure+meta
    outside=C.used(C.ROOT/'stage/runs')-C.used(C.OUT)
    assert bound<p['max_bytes'] and outside+p['max_bytes']+p['margin_bytes']<p['admission_bytes']
    C.save(C.DOC/'BUDGET.json',dict(structural_upper=bound,full_records=full,compact_exact=exact,one_full_inflight_failure=failure,metadata_logs_writepeak=meta,own=p['max_bytes'],outside=outside,all_literal_worst=True,new_model_files=0,physics=320560,commands=40,science=3000,audit=1000,prep300_once=True))
    # Actual complete previously audited inactive trajectory; all telemetry
    # remains identical when neither rule ever enters. Changed policy identity
    # is explicit and does not relabel the original record/model.
    wires=[json.loads(x) for x in gzip.decompress((C.ROOT/'stage/runs/t761_shared_native_transfer/latched/cases.jsonl.gz').read_bytes()).decode().splitlines()]
    rows=[R.decode_row(w,p) for w in wires if not w['exact']]
    row=next(r for r in rows if r['job_id']=='T761_layout1_sector2');data=R.load_fresh(row)
    q=A.frozen(p,str(path));assert q.actual_unique_tensor_bytes()==2945672 and not q.gate.latched
    check=copy.deepcopy(row);check.update(policy_hash=q.phash(),request=dict(model=str(path),job=row['request']['job']))
    N.inspect(p,data,check);forwards=len(data['states'])
    blob,_=K.encode(data);rebuilt,_=K.decode(blob);R.compare(data,rebuilt);assert len(blob)<=p['record_bounds'][row['job_id']]
    bad={k:v.copy() for k,v in data.items()};bad['actions'][0,0]+=.01;wrong=copy.deepcopy(check);wrong.update(array_hashes={k:A.digest(v) for k,v in bad.items()},array_digest=A.digest(bad))
    try:N.inspect(p,bad,wrong)
    except AssertionError:pass
    else:raise AssertionError('Corrupt action accepted')
    # The active prefix is genuinely causal through its initial activation.
    gain=next(r for r in rows if r['job_id']=='T761_layout0_sector0');g=R.load_fresh(gain);first=int(np.flatnonzero(g['gate_mode'])[0]);q=A.frozen(p,str(path));hidden=None
    for i,x in enumerate(g['states'][:first+1]):
        command,_,hidden,_=q.step(torch.tensor(x[None]),hidden);assert K.same(command[0].numpy(),g['actions'][i]);assert K.same(q.tree_tape[-1]['normal_hidden_after'],g['normal_hidden_after'][i]);forwards+=1
    assert int(q.tree_tape[-1]['gate_mode'])==1 and q.gate.entries==1
    # Pure gate sequence red/green with equal feature/packet; persistent versus
    # instantaneous differ only after an already eligible first entry.
    G=A.Parent.G;centers=q.centers;radii=q.radii;left=G.Gate(centers,radii,True);right=G.Gate(centers,radii,False)
    x=g['states'][first].copy();x[119]=0.;feature=np.r_[g['hidden_before'][first],q.normal.normalized(torch.tensor(x[None]))[0].detach().numpy()]
    assert left.update(x,feature)['mode']==right.update(x,feature)['mode']==1
    x[119]=1.;far=np.full_like(feature,1e6)
    assert left.update(x,far)['mode']==1 and right.update(x,far)['mode']==0
    assert K.selftest()['state']=='PASS'
    # Corrupt explicit override rejected before loading original checkpoint.
    wrong_manifest=copy.deepcopy(manifest);wrong_manifest['integration']='latched';badpath=C.DOC/'invalid_override.json';C.save(badpath,wrong_manifest)
    try:A.frozen(p,badpath)
    except AssertionError:pass
    else:raise AssertionError('Wrong termination identity accepted')
    # Actual native factory/state/geometry reused unchanged; workers execute
    # candidate forward then stop before the first physical step.
    ctx=R.mp.get_context('spawn');counts=ctx.RawArray('q',2);folder=C.OUT/'worker_preflight';folder.mkdir();wp=dict(p,out=str(folder),native_stop_epoch=stop-5,max_physics=1)
    pool=R.Pool(wp,counts,lambda:None)
    try:
        for j in p['jobs']:
            values,error=pool.request([dict(model=str(path),job=j,seed=None,query=False,cancel_probe=True)])
            assert error is None and len(values)==1 and values[0][1]['state']=='CANCEL_PASS' and sum(counts)==0
    finally:pool.close()
    hp=C.OUT/'helper_preflight';hp.mkdir();(C.DOC/'helper_preflight').mkdir();C.save(hp/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(hp/'status.json',dict(child_pid=None))
    cmd=['systemd-run','--user','--unit=stage-t762-helper-test','--collect','--wait','--pipe','--slice=stage-weekend-20261127.slice','--property=AllowedCPUs=15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M','--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={C.ROOT}',sys.executable,str(HERE/'run.py'),'helper','preflight']
    done=subprocess.run(cmd,capture_output=True,text=True,timeout=15);assert done.returncode==0,done.stderr
    files={f:h for f,h,size,stamp in C.read(C.ROOT/'stage/experiments/t761_shared_native_transfer/inputs.json')}
    for folder in [C.ROOT/'stage/experiments/t761_shared_native_transfer',C.ROOT/'stage/runs/t761_shared_native_transfer',C.WEEK/'t761']:
        for f in folder.rglob('*'):
            if f.is_file():files[str(f)]=C.sha(f)
    files[str(path)]=C.sha(path);files[ref['path']]=ref['sha256'];p['source_files']=files;C.save(C.OUT/'prepared.json',p);assert time.time()<stop
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',elapsed_seconds=time.time()-start,management_commands=14,model_forward_steps=forwards,native=0,Actor=0,Value=0,optimizer=0,new_model_pack_copy=0,new_geometry_fit=0,all4actual_worker_cancel=True,full_inactive_payload_inspector=True,initial_active_prefix_through_first_mode=True,gate_latched_mask_redgreen=True,codec_corrupt_redgreen=True,distinct_policy_identity=True,original_model_sha=ref['sha256'],actual_unique_tensor_bytes=2945672,actual_helper=True))
    print('T762_PREFLIGHT_PASS',flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:C.save(C.DOC/'PREPARATION_FAILURE.json',dict(epoch=time.time(),error=traceback.format_exc(),originals_preserved=True));raise
