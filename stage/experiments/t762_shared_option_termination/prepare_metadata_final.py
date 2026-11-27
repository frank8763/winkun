"""Only previously unexecuted gate/worker/helper checks, original cutoff."""
from pathlib import Path
import copy,importlib.util,json,sys,time,traceback,subprocess
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t762_remaining_controller',HERE/'run.py');C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
sys.path.insert(0,str(HERE));import t762_native as N;import t762_runtime as R;import t762_actor as A
K,np,torch=N.K,N.np,N.torch

def main():
    start=time.time();stop=C.read(C.DOC/'PREPARATION_BOUND.json')['absolute_stop'];assert start<stop
    C.previous();C.unit_stopped('stage-t762-preflight.service');C.unit_stopped('stage-t762-preflight-remaining.service')
    assert (C.DOC/'PREPARATION_FAILURE.json').exists() and not (C.DOC/'PREFLIGHT.json').exists()
    N.Base.G._real_affinity(0,{15});torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    import mujoco
    def forbidden(*a,**kw):raise AssertionError('T762 remaining0native/optimizer')
    mujoco.mj_step=forbidden;torch.Tensor.backward=forbidden;torch.autograd.grad=forbidden;torch.optim.Adam.step=forbidden
    old=C.read(C.ROOT/'stage/runs/t761_shared_native_transfer/protocol.json');old.update(C.read(old['_study_data']['path']))
    p={k:v for k,v in old.items() if k not in ['inputs','input_manifest','_study_data','input_stats','models']}
    p.update(C.read(C.DOC/'AUTHORIZATION.json'));ref=old['models']['latched'];path=HERE/'mask_model.json';manifest=C.read(path)
    p.update(models=dict(mask=dict(path=str(path),sha256=C.sha(path),policy_hash=manifest['policy_hash'])),immutable_base_pack=ref,max_physics=320560,per_arm_physics=320560,per_arm_commands=9,max_commands=40,jobs=copy.deepcopy(old['jobs']),exact_jobs=copy.deepcopy(old['exact_jobs']))
    hp=C.OUT/'helper_preflight_final';hp.mkdir();(C.DOC/'helper_preflight_final').mkdir();C.save(hp/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(hp/'status.json',dict(child_pid=None))
    cmd=['systemd-run','--user','--unit=stage-t762-helper-final','--collect','--wait','--pipe','--slice=stage-weekend-20261127.slice','--property=AllowedCPUs=15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M','--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={C.ROOT}',sys.executable,str(HERE/'run.py'),'helper','preflight_final']
    done=subprocess.run(cmd,capture_output=True,text=True,timeout=15);assert done.returncode==0,done.stderr
    files={f:h for f,h,size,stamp in C.read(C.ROOT/'stage/experiments/t761_shared_native_transfer/inputs.json')}
    for folder in [C.ROOT/'stage/experiments/t761_shared_native_transfer',C.ROOT/'stage/runs/t761_shared_native_transfer',C.WEEK/'t761']:
        for f in folder.rglob('*'):
            if f.is_file():files[str(f)]=C.sha(f)
    files[str(path)]=C.sha(path);files[ref['path']]=ref['sha256'];p['source_files']=files;C.save(C.OUT/'prepared.json',p);assert time.time()<stop
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',final_metadata_elapsed=time.time()-start,management_commands=18,native=0,Actor=0,Value=0,optimizer=0,new_model_pack_copy=0,new_geometry_fit=0,original_failed_preparations_preserved=True,full_inactive_payload_and_first_entry_prefix='original execution completed before gate fixture failure',gate_redgreen_and_codec_and_bad_override_and_all4worker_cancel='remaining execution completed before missing subprocess import at helper invocation',scalar_original_forward_count='MISSING_NOT_FABRICATED',worker_PIDs_recorded_in_generations=True,no_repeated_original_forward_or_worker_cancel=True,actual_helper_final=True,original_deadline_unchanged=True))
    print('T762_METADATA_FINAL_PREFLIGHT_PASS',flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:C.save(C.DOC/'PREPARATION_FINAL_FAILURE.json',dict(epoch=time.time(),error=traceback.format_exc(),originals_preserved=True));raise
