from pathlib import Path
import importlib.util,json,os,subprocess,time,traceback,hashlib,ast

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('t729r2_prepare_controller',HERE/'run.py');C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)
import acquisition_native as RN
import receive_preflight

def main():
    start=time.time();C.old_stopped();C.unit_stopped(C.UNIT);assert not C.OUT.exists();C.OUT.mkdir()
    RN.Base.G._real_affinity(0,set(range(8,16)));C.A.torch.set_num_threads(1)
    import mujoco
    mujoco.mj_step=lambda *args,**kwargs:(_ for _ in ()).throw(AssertionError('No preparation physics'))
    previous_spec=importlib.util.spec_from_file_location('t729r2_original_controller',C.ROOT/'stage/experiments/t729_unexecuted_recovery/run.py');previous=importlib.util.module_from_spec(previous_spec);previous_spec.loader.exec_module(previous);p=dict(previous.root_plan())
    p.update(C.read(C.DOC/'AUTHORIZATION.json'));p['original_schedule']=list(p['original_schedule']);prior_totals=C.read(C.OLD/'LEDGER.json')['totals'];p['consumed_original']=dict(prior_totals,physics=p['consumed_original']['physics']+prior_totals['physics'],commands=p['consumed_original']['commands']+prior_totals['commands']);p['combined_original_bytes']=1664*2**20
    p['max_bytes']=960*2**20;p['child_bytes']=512*2**20;p['original_failed_root']=str(C.OLD)
    p['safe_final_model']=C.read(C.ORIGINAL/'safe_terminal_target_train/summary.json')['model'];assert C.read(C.ORIGINAL/'safe_terminal_target_train/audit.json')['state']=='PASS'
    schedule=C.schedule(p);assert len(schedule)==6 and all(not (x['kind']=='train' and x['arm']=='safe_terminal_target') for x in schedule)
    assert sum(x['max_physics'] for x in schedule)+p['consumed_original']['physics']<=p['original_max_physics']
    assert sum(x['max_commands'] for x in schedule)+p['consumed_original']['commands']<=p['original_max_commands']
    storage=856753223+sum(p['job_file_bounds'][j['id']] for name in ['prospective24'] for j in p['panels'][name]['jobs']+p['panels'][name]['exact_jobs'])+8*2**20
    assert storage<p['max_bytes'] and C.used(C.ORIGINAL)+C.used(C.OLD)+p['max_bytes']<p['combined_original_bytes']
    assert C.used(C.ROOT/'stage/runs')+p['max_bytes']+128*2**20<p['admission_bytes']
    p['recovery_worst_end']=C.admission(p,schedule,300)
    original_learning=C.ROOT/'stage/experiments/t729_mechanism_comparison/t729_learning.py';new_learning=HERE/'t729r2_learning.py'
    assert new_learning.read_text().replace('t729r2','t729')==original_learning.read_text()
    assert C.read(C.ROOT/'stage/docs/overnight_20261125_26/t729/PREFLIGHT.json')['state']=='PASS'
    provenance=dict(original_preflight_sha256=C.sha(C.ROOT/'stage/docs/overnight_20261125_26/t729/PREFLIGHT.json'),original_learning_sha256=C.sha(original_learning),new_learning_sha256=C.sha(new_learning),learning_identical_except_local_module_name=True,new_optimizer_preflight=0,original_optimizer_preflight_reused=True)
    C.save(C.DOC/'SOURCE_PROVENANCE.json',provenance);probe=receive_preflight.main();C.save(C.DOC/'RECEIVE_RED_GREEN.json',probe)
    folder=C.OUT/'worker_preflight';folder.mkdir();wp=dict(p,out=str(folder),native_stop_epoch=time.time()+90,max_physics=1000);ctx=RN.Base.G.R.M.mp.get_context('spawn');counts=ctx.RawArray('q',8);parent,child_pipe=ctx.Pipe();child=ctx.Process(target=RN.worker,args=(child_pipe,0,wp,counts));child.start();child_pipe.close()
    try:
        assert parent.poll(40) and parent.recv()['state']=='READY';assert os.sched_getaffinity(child.pid)=={8}
        for model in [p['learner_initial']['path'],p['safe_final_model']['path'],str(C.ORIGINAL/'sigma_loader_probe.pt.gz')]:
            parent.send(dict(model=model,job=p['joint_rounds'][0]['jobs'][0],seed=None,query=False,cancel_probe=True));assert parent.poll(20) and parent.recv()['state']=='CANCEL_PASS' and sum(counts)==0
        parent.send(None);child.join(10);assert child.exitcode==0
    finally:
        if child.is_alive():child.terminate();child.join(5)
        parent.close()
    helper=C.OUT/'helper_preflight';helper.mkdir();(C.DOC/'helper_preflight').mkdir();C.save(helper/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(helper/'status.json',dict(child_pid=None))
    command=['systemd-run','--user','--unit=stage-t729-partition-helper-test','--collect','--wait','--pipe','--property=Type=exec','--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M','--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={C.ROOT}','/usr/bin/python3',str(HERE/'run.py'),'helper','preflight'];result=subprocess.run(command,capture_output=True,text=True);assert result.returncode==0,result.stderr
    for key in ['inputs','input_stats','_input_manifest','_study_data','schedule']:p.pop(key,None)
    C.save(C.OUT/'prepared.json',p);C.save(C.DOC/'STORAGE_BOUND.json',dict(full_structural_upper=storage,own_max=p['max_bytes'],combined_old_max=p['combined_original_bytes'],old_actual=C.used(C.OLD),global_actual=C.used(C.ROOT/'stage/runs'),no_deletions=True))
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',receive_red_green=True,actual_three_checkpoint_worker_load=True,actual_helper=True,original_learning_code_equivalence=True,original_optimizer_preflight_reused=True,new_native=0,new_optimizer=0,elapsed_seconds=time.time()-start));print('T729R2_PREFLIGHT_PASS',flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:C.save(C.DOC/'PREPARATION_FAILURE.json',dict(error=traceback.format_exc(),raw_preserved=True,no_retry=True));raise
