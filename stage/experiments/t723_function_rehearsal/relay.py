"""One-shot offline relay; never prepares or trains while T722 is active."""
from pathlib import Path
import json,os,time,subprocess,traceback,sys,hashlib
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent;D=ROOT/'stage/docs/day_20261125/t723';PREV=ROOT/'stage/docs/day_20261125/t722'

def save(file,data):
    tmp=file.with_name(file.name+'.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');os.replace(tmp,file)
def read(file):return json.loads(file.read_text())
def stopped(unit):
    r=subprocess.check_output(['systemctl','--user','show',unit,'-p','MainPID','-p','ActiveState'],text=True);return 'MainPID=0' in r and ('ActiveState=inactive' in r or 'ActiveState=failed' in r)
def run_script(script,args,name,seconds):
    with (D/(name+'.log')).open('xb') as f:
        child=subprocess.Popen([str(ROOT/'run_stage.sh'),str(HERE/script),*args],cwd=ROOT,stdout=f,stderr=f,start_new_session=True)
        try:child.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid,15)
            try:child.wait(timeout=3)
            except subprocess.TimeoutExpired:os.killpg(child.pid,9);child.wait()
            raise
        assert child.returncode==0,(name,child.returncode)
def preparation_charge_on_failure():
    if (D/'REGISTERED.json').exists() or (D/'PREPARATION_FAILURE_CHARGED.json').exists():return
    f=ROOT/'stage/docs/weekend_20261120_23/LEDGER.json';l=read(f);l['science_seconds']+=1200;assert l['science_seconds']<=180000
    counters={who:0 for who in ['live','shadow','independent']};calls=D/'PREFLIGHT_CALLS.jsonl'
    if calls.exists():
        for line in calls.read_text().splitlines():
            r=json.loads(line)
            if r['stage']=='BEFORE':counters[r['who']]+=1
    l.setdefault('new_wednesday_experiments',[]).append(dict(id='T723_PREPARATION',state='FAILED_NO_FORMAL_SCIENCE',science_seconds=1200,new_Actor_Adam_each=counters,raw_preserved=True));save(f,l);save(D/'PREPARATION_FAILURE_CHARGED.json',dict(science_seconds=1200,Actor_Adam_each=counters))
def main():
    auth=read(D/'AUTHORIZATION.json')
    if (D/'RELAY_STARTED.json').exists():
        old=read(D/'RELAY_STARTED.json');assert not Path('/proc',str(old['pid'])).exists() and not (D/'RELAY_RESUMED.json').exists() and not (ROOT/'stage/runs/t723_function_rehearsal').exists()
        save(D/'RELAY_RESUMED.json',dict(pid=os.getpid(),prior_pid=old['pid'],epoch=time.time(),reason='Finish static orchestration checks before scientific preparation; no consumed work repeated'))
    else:save(D/'RELAY_STARTED.json',dict(pid=os.getpid(),epoch=time.time(),offline=True,unique=True))
    # Worst1200prep+3600fit+a complete eval/audits/closing reserve, no rollingdeadline.
    while True:
        if time.time()+1200+2400+1200+7350+990+300+180>=auth['absolute_all_stop']:save(D/'RELAY_DONE.json',dict(state='NOT_ADMITTED_FULL_WORST_PATH',no_new_science=True));return
        if time.time()+1200+2400>=auth['absolute_learning_stop']:save(D/'RELAY_DONE.json',dict(state='NOT_ADMITTED_LEARNING_TIME',no_new_science=True));return
        if stopped('stage-t722.service') and stopped('stage-t722-offline-finalizer.service') and (PREV/'FINALIZER_DONE.json').exists():break
        save(D/'RELAY_STATUS.json',dict(state='WAITING_T722_COMPLETE_EXIT_NO_PARALLEL_SCIENCE',epoch=time.time()));time.sleep(3)
    final=read(ROOT/'stage/runs/t722_mc_interpolation/FINAL_REPORT.json');paired=read(PREV/'PAIRED_RESULTS.json')
    if final['state']!='COMPLETE' or not paired['complete_all_panels']:save(D/'RELAY_DONE.json',dict(state='STOPPED_T722_INCOMPLETE_OR_FAILED',no_new_science=True,original_unchanged=True));return
    # Before running any new scientific/preparation process, extend old guards and inspect complete priorevidence.
    import importlib.util
    spec=importlib.util.spec_from_file_location('T723_relay_controller',HERE/'run.py');C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C);C.old_stopped()
    save(D/'PREREQUISITE_REVIEW.json',dict(state='PASS',T722_complete=True,T722_audits={name:v['audit'] for name,v in paired['panels'].items()},T722_model=paired['model'],T722_panels={name:dict(safe=v['safe'],collision=len(v['collision_ids'])) for name,v in paired['panels'].items()},one_fixed_next_candidate=True,no_selection_or_weight_change_based_on_results=True,epoch=time.time()))
    for file in HERE.glob('*.py'):
        # Syntax compilation only, no import/optimizer/model/native side effects.
        compile(file.read_text(),str(file),'exec')
    save(D/'RELAY_STATUS.json',dict(state='PREPARATION',epoch=time.time()))
    cmd=['systemd-run','--user','--unit=stage-t723-preflight','--collect','--wait','--property=Type=exec','--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=CPUQuota=800%','--property=Nice=19','--property=MemoryMax=8G','--property=MemorySwapMax=0','--property=KillMode=control-group','--property=TimeoutStopSec=5','--property=RuntimeMaxSec=1200',f'--property=WorkingDirectory={ROOT}',f'--property=StandardOutput=append:{D}/preparation.log','--property=StandardError=inherit','--setenv=CUDA_VISIBLE_DEVICES=',str(ROOT/'run_stage.sh'),str(HERE/'prepare.py')]
    try:
        result=subprocess.run(cmd,capture_output=True,text=True,timeout=1220);assert result.returncode==0,(result.stdout,result.stderr);assert read(D/'PREFLIGHT.json')['state']=='PASS'
    except BaseException:preparation_charge_on_failure();raise
    run_script('run.py',['register'],'register',90)
    # Durable local exact-tree snapshot, never waiting for Internet access.
    paths=['stage/experiments/t723_function_rehearsal','stage/docs/day_20261125/t723','stage/docs/weekend_20261120_23/LEDGER.json']
    subprocess.run(['git','add','--',*paths],cwd=ROOT,check=True);subprocess.run(['git','commit','-m','Seal T723 offline function-replay protocol and complete prerequisites'],cwd=ROOT,check=True)
    local=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip();tree=subprocess.check_output(['git','rev-parse','HEAD^{tree}'],cwd=ROOT,text=True).strip();save(D/'LOCAL_SOURCE_SNAPSHOT.json',dict(state='EXACT_LOCAL_GIT_SNAPSHOT',local_commit=local,root_tree=tree,remote_verification='DEFERRED_OFFLINE_AUTHORIZED',new_remote_requests=0,epoch=time.time()))
    run_script('run.py',['launch'],'launch',90)
    seconds=int(auth['absolute_all_stop']-time.time()-2);cmd=['systemd-run','--user','--unit=stage-t723-offline-finalizer','--collect','--property=Type=exec','--property=AllowedCPUs=15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=2G','--property=MemorySwapMax=0','--property=KillMode=control-group','--property=TimeoutStopSec=5',f'--property=RuntimeMaxSec={seconds}',f'--property=WorkingDirectory={ROOT}',f'--property=StandardOutput=append:{D}/offline_finalizer.log','--property=StandardError=inherit','--setenv=CUDA_VISIBLE_DEVICES=',str(ROOT/'run_stage.sh'),str(HERE/'offline_finalize.py')];subprocess.run(cmd,check=True)
    save(D/'RELAY_DONE.json',dict(state='LAUNCHED_T723_AND_LOCAL_FINALIZER',no_next_after_T723=True,network_required=False,epoch=time.time()))
if __name__=='__main__':
    try:main()
    except BaseException:save(D/'RELAY_FAILURE.json',dict(error=traceback.format_exc(),all_originals_preserved=True,no_automatic_retry=True,epoch=time.time()));raise
