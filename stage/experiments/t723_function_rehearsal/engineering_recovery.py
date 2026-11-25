"""One supervised pre-registration import repair, never replaying science."""
from pathlib import Path
import importlib.util,subprocess,time,traceback,os
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t723_recovery_relay_helpers',HERE/'relay.py');R=importlib.util.module_from_spec(s);s.loader.exec_module(R)
D,ROOT=R.D,R.ROOT

def main():
    assert not (D/'ENGINEERING_RECOVERY_STARTED.json').exists()
    proof=R.read(D/'ENGINEERING_RECOVERY.json');auth=R.read(D/'AUTHORIZATION.json')
    assert time.time()+600+2400<auth['absolute_learning_stop']
    assert time.time()+600+2400+1200+7350+990+300+300<auth['absolute_all_stop']
    for u in ['stage-t722.service','stage-t722-offline-finalizer.service','stage-t723-relay.service','stage-t723-preflight.service','stage-t723.service','stage-t723-offline-finalizer.service']:assert R.stopped(u),u
    assert not (D/'REGISTERED.json').exists();assert not (ROOT/'stage/runs/t723_function_rehearsal/protocol.json').exists()
    R.save(D/'ENGINEERING_RECOVERY_STARTED.json',dict(pid=os.getpid(),epoch=time.time(),originals_preserved=True))
    cmd=['systemd-run','--user','--unit=stage-t723-preflight-recovery','--collect','--wait','--property=Type=exec','--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=CPUQuota=800%','--property=Nice=19','--property=MemoryMax=8G','--property=MemorySwapMax=0','--property=KillMode=control-group','--property=TimeoutStopSec=5','--property=RuntimeMaxSec=600',f'--property=WorkingDirectory={ROOT}',f'--property=StandardOutput=append:{D}/preparation_recovery.log','--property=StandardError=inherit','--setenv=CUDA_VISIBLE_DEVICES=',str(ROOT/'run_stage.sh'),str(HERE/'prepare.py')]
    result=subprocess.run(cmd,capture_output=True,text=True,timeout=615);assert result.returncode==0,(result.stdout,result.stderr);assert R.read(D/'PREFLIGHT.json')['state']=='PASS'
    assert R.read(D/'PREFLIGHT.json')['elapsed_seconds']+4<1200
    R.run_script('run.py',['register'],'recovery_register',90)
    subprocess.run(['git','add','--','stage/experiments/t723_function_rehearsal','stage/docs/day_20261125/t723','stage/docs/weekend_20261120_23/LEDGER.json'],cwd=ROOT,check=True)
    subprocess.run(['git','commit','-m','Repair T723 inherited module collision and seal unused scientific blocks'],cwd=ROOT,check=True)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip();tree=subprocess.check_output(['git','rev-parse','HEAD^{tree}'],cwd=ROOT,text=True).strip()
    R.save(D/'LOCAL_SOURCE_SNAPSHOT.json',dict(state='EXACT_LOCAL_GIT_SNAPSHOT',local_commit=commit,root_tree=tree,remote_verification='DEFERRED_OFFLINE_AUTHORIZED',new_remote_requests=0,epoch=time.time()))
    R.run_script('run.py',['launch'],'recovery_launch',90)
    seconds=int(auth['absolute_all_stop']-time.time()-2)
    cmd=['systemd-run','--user','--unit=stage-t723-offline-finalizer','--collect','--property=Type=exec','--property=AllowedCPUs=15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=2G','--property=MemorySwapMax=0','--property=KillMode=control-group','--property=TimeoutStopSec=5',f'--property=RuntimeMaxSec={seconds}',f'--property=WorkingDirectory={ROOT}',f'--property=StandardOutput=append:{D}/offline_finalizer.log','--property=StandardError=inherit','--setenv=CUDA_VISIBLE_DEVICES=',str(ROOT/'run_stage.sh'),str(HERE/'offline_finalize.py')]
    subprocess.run(cmd,check=True)
    R.save(D/'ENGINEERING_RECOVERY_DONE.json',dict(state='LAUNCHED_UNUSED_T723_AND_LOCAL_FINALIZER',epoch=time.time(),original_errors_preserved=True,old_failed_preparation_1200_charge_preserved=True,registration_additional_preparation_charge=0,no_more_successors=True))
if __name__=='__main__':
    try:main()
    except BaseException:R.save(D/'ENGINEERING_RECOVERY_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),no_retry=True,originals_preserved=True));raise
