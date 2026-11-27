"""Only previously unexecuted gate/worker/helper checks, original cutoff."""
from pathlib import Path
import copy,importlib.util,json,sys,time,traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t762_remaining_controller',HERE/'run.py');C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
sys.path.insert(0,str(HERE));import t762_native as N;import t762_runtime as R;import t762_actor as A
K,np,torch=N.K,N.np,N.torch

def main():
    start=time.time();stop=C.read(C.DOC/'PREPARATION_BOUND.json')['absolute_stop'];assert start<stop
    C.previous();C.unit_stopped('stage-t762-preflight.service')
    assert (C.DOC/'PREPARATION_FAILURE.json').exists() and not (C.DOC/'PREFLIGHT.json').exists()
    N.Base.G._real_affinity(0,{15});torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    import mujoco
    def forbidden(*a,**kw):raise AssertionError('T762 remaining0native/optimizer')
    mujoco.mj_step=forbidden;torch.Tensor.backward=forbidden;torch.autograd.grad=forbidden;torch.optim.Adam.step=forbidden
    old=C.read(C.ROOT/'stage/runs/t761_shared_native_transfer/protocol.json');old.update(C.read(old['_study_data']['path']))
    p={k:v for k,v in old.items() if k not in ['inputs','input_manifest','_study_data','input_stats','models']}
    p.update(C.read(C.DOC/'AUTHORIZATION.json'));ref=old['models']['latched'];path=HERE/'mask_model.json';manifest=C.read(path)
    p.update(models=dict(mask=dict(path=str(path),sha256=C.sha(path),policy_hash=manifest['policy_hash'])),immutable_base_pack=ref,max_physics=320560,per_arm_physics=320560,per_arm_commands=9,max_commands=40,jobs=copy.deepcopy(old['jobs']),exact_jobs=copy.deepcopy(old['exact_jobs']))
    # Failed pure gate fixture changed packet time to reset then recomputed
    # normalized feature, moving it outside support. Use explicit synthetic
    # center eligibility here; no failed real physics is being re-consumed.
    value=A.Shared.unpack(Path(ref['path']).read_bytes());centers=value['centers'].numpy();radii=value['radii'].numpy()
    left=A.Parent.G.Gate(centers,radii,True);right=A.Parent.G.Gate(centers,radii,False)
    x=np.zeros(120,np.float32);x[48]=.15;feature=centers[0].copy()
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
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',remaining_elapsed_seconds=time.time()-start,management_commands=14,native=0,Actor=0,Value=0,optimizer=0,new_model_pack_copy=0,new_geometry_fit=0,all4actual_worker_cancel=True,full_inactive_payload_inspector_and_initial_entry_prefix='completed in original failed-preparation execution before pure gate fixture assertion; retained source and traceback',prior_trace_scalar_forward_count='MISSING_NOT_FABRICATED',no_repeated_original_model_fixture=True,gate_redgreen_synthetic_explicit_feature=True,codec_corrupt_redgreen=True,distinct_policy_identity=True,original_model_sha=ref['sha256'],actual_helper=True,original_deadline_unchanged=True,original_failure_preserved=True))
    print('T762_REMAINING_PREFLIGHT_PASS',flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:C.save(C.DOC/'PREPARATION_REMAINING_FAILURE.json',dict(epoch=time.time(),error=traceback.format_exc(),originals_preserved=True));raise
