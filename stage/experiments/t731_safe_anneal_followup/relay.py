"""Single offline conditional continuation; no model imports while waiting."""
from pathlib import Path
import datetime,fcntl,hashlib,json,os,shutil,subprocess,time,traceback
from relay_gate import decide

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DOC=ROOT/'stage/docs/overnight_20261125_26/t731'
OUT=ROOT/'stage/runs/t731_safe_anneal_followup'
PRIOR=ROOT/'stage/runs/t729_remaining_after_partition'
PRIOR_DOC=ROOT/'stage/docs/overnight_20261125_26/t729_partition'
UNIT='stage-t731.service'
FINALIZER='stage-t731-offline-finalizer.service'

def read(path):return json.loads(Path(path).read_text())

def save(path,value):
    temporary=Path(str(path)+'.writing')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')
    temporary.replace(path)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def unit_properties(unit):
    result=subprocess.run(['systemctl','--user','show',unit,'-p','MainPID','-p','ActiveState'],capture_output=True,text=True,timeout=10)
    return dict(line.split('=',1) for line in result.stdout.splitlines() if '=' in line)

def inactive(unit):
    values=unit_properties(unit)
    return values.get('MainPID')=='0' and values.get('ActiveState') in ['inactive','failed']

def verify_contract():
    contract=read(DOC/'RELAY_RESOURCE_CONTRACT.json')
    assert all(sha(path)==expected for path,expected in contract['source_inputs'].items()),'Conditional source changed'
    return contract

def used(path):return sum(file.stat().st_size for file in Path(path).rglob('*') if file.is_file())

def budget_reasons(now,used_bytes,free_bytes,ledger,authorization):
    reasons=[]
    cursor=now+1200
    stages=[(3000,900),(3000,360),(2700,300),(600,150),(750,180)]
    for index,(main,audit) in enumerate(stages):
        if index==0 and cursor+main>=authorization['absolute_learning_stop']:reasons.append('FULL_TRAINING_BEFORE_LEARNING_STOP')
        if cursor+main>=authorization['absolute_native_stop']:reasons.append('FULL_NATIVE_BEFORE_NATIVE_STOP')
        cursor+=main+audit+60
    if cursor+300>=authorization['absolute_all_stop']:reasons.append('FULL_CLOSE_BEFORE_ALL_STOP')
    if used_bytes+832*2**20+128*2**20>=authorization['admission_bytes']:reasons.append('FULL_STORAGE_WITH_MARGIN')
    if used_bytes+832*2**20>=authorization['hard_global_bytes']:reasons.append('GLOBAL_HARD_BYTES')
    if free_bytes<=authorization['free_required_bytes']:reasons.append('FREE_40GiB')
    for key,extra,cap in [('physics',38731761,1500000000),('commands',1298,45000),('science_seconds',10050+900+300,180000),('audit_seconds',1890,18000)]:
        if ledger[key]+extra>cap:reasons.append('CAMPAIGN_'+key)
    return reasons,cursor+300

def verify_predecessor():
    assert inactive('stage-t729-partition.service') and inactive('stage-t729-partition-offline-finalizer.service')
    sealed=read(PRIOR/'SEALED.json');driver=read(PRIOR/'DRIVER_STARTED.json')
    assert sealed['all_scientific_processes_stopped'] and sealed['helper_stopped']
    assert all(not Path('/proc',str(pid)).exists() for pid in sealed['scientific_pids']+[driver['pid']])
    assert read(PRIOR_DOC/'FINALIZER_DONE.json')['state']=='STOPPED'
    assert not (PRIOR_DOC/'FINALIZER_FAILURE.json').exists()
    results=read(PRIOR_DOC/'PAIRED_RESULTS.json');decision=decide(results)
    if decision!='ELIGIBLE_FIXED_FOLLOWUP':return decision
    protocol=read(PRIOR/'protocol.json');manifest=protocol['_input_manifest'];assert sha(manifest['path'])==manifest['sha256']
    assert all(sha(path)==expected for path,expected,*_ in read(manifest['path']))
    for arm in ['sigma_annealing']:
        assert read(PRIOR/(arm+'_train')/'audit.json')['state']=='PASS'
        for panel,value in results['arms'][arm]['panels'].items():
            folder=PRIOR/(arm+'_'+panel);assert read(folder/'audit.json')['state']=='PASS'
            summary=read(folder/'summary.json');assert summary['state']=='COMPLETE' and summary['success']==value['safe'] and sorted(summary['success_ids'])==sorted(value['success_ids'])
    return decision

def command(arguments,filename,timeout):
    with (DOC/filename).open('xb') as stream:
        result=subprocess.run(arguments,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=timeout)
    assert result.returncode==0,(filename,result.returncode)

def charge_failed_preparation():
    ledger_path=ROOT/'stage/docs/weekend_20261120_23/LEDGER.json';ledger=read(ledger_path)
    if not any(item['id']=='T731' for item in ledger.get('new_wednesday_experiments',[])):
        ledger['science_seconds']+=900
        ledger.setdefault('new_wednesday_experiments',[]).append(dict(id='T731',state='PREPARATION_FAILED_NO_RETRY',out=str(OUT),preparation_science_seconds=900,new_Actor_Value_Adam_each=50,new_RL=True))
        save(ledger_path,ledger)
    save(DOC/'PREPARATION_FAILURE_CHARGED.json',dict(preparation_science_upper=900,unique_charge=True,raw_preserved=True))

def start_finalizer(authorization):
    assert inactive(FINALIZER) and not (DOC/'FINALIZER_STARTED.json').exists()
    arguments=['systemd-run','--user','--unit=stage-t731-offline-finalizer','--collect','--property=Type=exec','--property=AllowedCPUs=15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=2G','--property=MemorySwapMax=0','--property=KillMode=control-group',f'--property=RuntimeMaxSec={int(authorization["absolute_all_stop"]-time.time()-3)}',f'--property=WorkingDirectory={ROOT}',f'--property=StandardOutput=append:{DOC}/offline_finalizer.log','--property=StandardError=inherit','--setenv=CUDA_VISIBLE_DEVICES=','--setenv=OMP_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1',str(ROOT/'run_stage.sh'),str(HERE/'offline_finalize.py')]
    result=subprocess.run(arguments,capture_output=True,text=True,timeout=20);assert result.returncode==0,result.stderr
    save(DOC/'FINALIZER_LAUNCH.json',dict(epoch=time.time(),unit=FINALIZER,local_only=True))

def main():
    lock=(DOC/'relay.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    contract=verify_contract();authorization=read(DOC/'AUTHORIZATION.json')
    assert not (DOC/'RELAY_RESOURCE_STARTED.json').exists() and not (OUT/'launch.json').exists()
    save(DOC/'RELAY_RESOURCE_STARTED.json',dict(pid=os.getpid(),epoch=time.time(),state='WAITING_T729',network_required=False))
    while not (inactive('stage-t729-partition.service') and inactive('stage-t729-partition-offline-finalizer.service')):
        if time.time()+13740>=authorization['absolute_all_stop']:
            save(DOC/'DONE_RESOURCE.json',dict(state='NOT_ADMITTED_WAIT_EXHAUSTED_FULL_BUDGET',no_science_launch=True,epoch=time.time()));return
        time.sleep(15)
    verify_contract();decision=verify_predecessor()
    if decision!='ELIGIBLE_FIXED_FOLLOWUP':
        save(DOC/'DONE_RESOURCE.json',dict(state=decision,no_science_launch=True,epoch=time.time()));return
    assert inactive('stage-t731-relay.service');assert inactive('stage-t730-relay.service') and inactive('stage-t730.service') and inactive('stage-t730-offline-finalizer.service');assert inactive(UNIT) and inactive(FINALIZER) and not OUT.exists() and not (DOC/'REGISTERED.json').exists()
    ledger=read(ROOT/'stage/docs/weekend_20261120_23/LEDGER.json');own_used=used(ROOT/'stage/runs');free=shutil.disk_usage(ROOT).free
    reasons,worst_end=budget_reasons(time.time(),own_used,free,ledger,authorization)
    save(DOC/'ADMISSION.json',dict(reasons=reasons,global_runs_bytes=own_used,free_bytes=free,worst_end=worst_end,epoch=time.time(),max_bytes=832*2**20))
    if reasons:
        save(DOC/'DONE_RESOURCE.json',dict(state='NOT_ADMITTED_FULL_BUDGET',reasons=reasons,no_science_launch=True,epoch=time.time()));return
    save(DOC/'GATE.json',dict(state='ADMITTED_FOR_PREFLIGHT',predecessor_results_sha256=sha(PRIOR_DOC/'PAIRED_RESULTS.json'),predecessor_sigma_control_complete=True,original_safe_exposed174_missing=True,predecessor_actual_exit=True,epoch=time.time()))
    (DOC/'PREFLIGHT_CALLS.jsonl').open('x').close()
    preparation_started=False
    try:
        preparation_started=True
        preparation=['systemd-run','--user','--unit=stage-t731-preflight','--collect','--wait','--pipe','--property=Type=exec','--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=CPUQuota=800%','--property=Nice=19','--property=MemoryMax=8G','--property=MemorySwapMax=0','--property=KillMode=control-group','--property=RuntimeMaxSec=900',f'--property=WorkingDirectory={ROOT}','--setenv=CUDA_VISIBLE_DEVICES=','--setenv=OMP_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1',str(ROOT/'run_stage.sh'),str(HERE/'prepare.py')]
        command(preparation,'preflight.log',930)
        verify_contract();assert read(DOC/'PREFLIGHT.json')['state']=='PASS'
        command([str(ROOT/'run_stage.sh'),str(HERE/'run.py'),'register'],'register.log',60)
        paths=['stage/experiments/t731_safe_anneal_followup','stage/docs/overnight_20261125_26/t731','stage/docs/weekend_20261120_23/LEDGER.json']
        subprocess.run(['git','add','--',*paths],cwd=ROOT,check=True,timeout=30)
        command(['git','commit','-m','Register fixed conditional combined mechanism continuation'],'source_snapshot.log',60)
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip();tree=subprocess.check_output(['git','rev-parse','HEAD^{tree}'],cwd=ROOT,text=True).strip()
        save(DOC/'LOCAL_SOURCE_SNAPSHOT.json',dict(state='EXACT_LOCAL_GIT_SNAPSHOT',local_commit=commit,root_tree=tree,remote_verification='DEFERRED_OFFLINE_AUTHORIZED',new_remote_requests=0,epoch=time.time()))
        command([str(ROOT/'run_stage.sh'),str(HERE/'run.py'),'launch'],'launch.log',60)
        assert (OUT/'launch.json').exists();start_finalizer(authorization)
        save(DOC/'RELAY_STATE.json',dict(state='LAUNCHED_ONE_COMBINED_ARM',unit=UNIT,finalizer=FINALIZER,epoch=time.time(),network_required=False))
        while not (inactive(UNIT) and inactive(FINALIZER)):
            if time.time()>=authorization['absolute_all_stop']-30:
                subprocess.run(['systemctl','--user','stop',UNIT,FINALIZER],timeout=20,check=True);break
            time.sleep(15)
        assert inactive(UNIT) and inactive(FINALIZER)
        result=read(DOC/'PAIRED_RESULTS.json') if (DOC/'PAIRED_RESULTS.json').exists() else None
        save(DOC/'DONE_RESOURCE.json',dict(state='FINISHED' if result is not None else 'MISSING_FINAL_ANALYSIS',scientific_state=read(OUT/'FINAL_REPORT.json').get('state') if (OUT/'FINAL_REPORT.json').exists() else 'MISSING',no_next_science=True,epoch=time.time()))
    except BaseException:
        for unit in ['stage-t731-preflight.service',UNIT,FINALIZER]:
            if not inactive(unit):subprocess.run(['systemctl','--user','stop',unit],timeout=20,check=True)
        assert all(inactive(unit) for unit in ['stage-t731-preflight.service',UNIT,FINALIZER])
        if preparation_started:charge_failed_preparation()
        raise

if __name__=='__main__':
    try:main()
    except BaseException:
        save(DOC/'RELAY_RESOURCE_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),no_retry=True,originals_preserved=True))
        for unit in [UNIT,FINALIZER]:
            if not inactive(unit):subprocess.run(['systemctl','--user','stop',unit],timeout=20,check=False)
        raise
