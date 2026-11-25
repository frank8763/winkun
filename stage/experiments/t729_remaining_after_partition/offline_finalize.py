"""Offline paired reporting after every registered scientific process exits."""
from pathlib import Path
import importlib.util,json,gzip,subprocess,time,os,traceback
HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('t729r2_finalizer_controller',HERE/'run.py');C=importlib.util.module_from_spec(sp);sp.loader.exec_module(C)
D,O=C.DOC,C.OUT

def analysis():
    started=time.time();p=C.root_plan();final=C.read(O/'FINAL_REPORT.json');arms={}
    controls={name:C.read(C.ROOT/path) for name,path in dict(T727='stage/docs/day_20261125/t727/PAIRED_RESULTS.json',T726='stage/docs/day_20261125/t726/PAIRED_RESULTS.json',MC='stage/docs/overnight_20261124_25/t721/PAIRED_RESULTS.json').items()}
    for arm in ['safe_terminal_target','sigma_annealing']:
        panels={};complete=True
        for name,panel in p['panels'].items():
            folder=(C.ORIGINAL if arm=='safe_terminal_target' and name in ['old403','exposed174'] else C.OLD if arm=='safe_terminal_target' and name=='recovery18' else O)/(arm+'_'+name);sm=C.read(folder/'summary.json') if (folder/'summary.json').exists() else {};au=C.read(folder/'audit.json') if (folder/'audit.json').exists() else {};valid=sm.get('state')=='COMPLETE' and au.get('state')=='PASS';complete &=valid
            ss=set(sm.get('success_ids',[]));comparison={}
            for key,control in controls.items():
                old=control['arms']['mc1']['panels'][name] if key=='MC' else control['panels'][name];baseline=set(old['success_ids']);comparison[key]=dict(safe=old['safe'],collision=len(old['collision_ids']),gained=sorted(ss-baseline) if valid else None,lost=sorted(baseline-ss) if valid else None)
            if name=='old403':bs=set(p['required403_ids'])-set(p['baseline_old403_lost'])
            elif name=='exposed174':bs={r['job_id'] for r in panel['baseline_rows'] if C.M.N.T.Prior.safe(r)}
            elif name=='prospective24':bs=set(controls['MC']['prospective_B0']['success_ids'])
            else:bs=None
            panels[name]=dict(verified=valid,state=sm.get('state','MISSING'),audit=au.get('state','MISSING'),safe=sm.get('success') if valid else None,total=len(panel['jobs']),success_ids=sorted(ss) if valid else None,collision_ids=sm.get('collision_ids') if valid else None,timeout_ids=sm.get('timeout_ids') if valid else None,boundary_ids=sm.get('boundary_ids') if valid else None,B0_safe=len(bs) if bs is not None else None,gained_vs_B0=sorted(ss-bs) if valid and bs is not None else None,lost_vs_B0=sorted(bs-ss) if valid and bs is not None else None,comparisons=comparison)
        folder=(C.ORIGINAL if arm=='safe_terminal_target' else O)/(arm+'_train');training=C.read(folder/'summary.json') if (folder/'summary.json').exists() else {};ta=C.read(folder/'audit.json') if (folder/'audit.json').exists() else {};complete &=training.get('state')=='COMPLETE' and ta.get('state')=='PASS'
        practical=complete and panels['old403']['safe']>=383 and panels['exposed174']['safe']>=102 and len(panels['exposed174']['collision_ids'])<=41
        arms[arm]=dict(complete_all_panels=bool(complete),practical_marker=bool(practical),model=training.get('model'),training_audit=ta.get('state','MISSING'),panels=panels)
    result=dict(state=final['state'],complete_all_arms=all(a['complete_all_panels'] for a in arms.values()),original_root_state='FAILED',original_failed_not_overwritten=True,original_cost=C.read(C.ORIGINAL/'LEDGER.json'),first_recovery_cost=C.read(C.OLD/'LEDGER.json'),original_safe_exposed174_missing=True,arms=arms,cost=C.read(O/'LEDGER.json'),retained='T698',no_promotion=True,single_training_seed=True,all_sets_exposed_same_map=True,epoch=time.time());C.save(D/'PAIRED_RESULTS.json',result)
    lines=['# T729R2 fixed objective and sampling mechanism comparison','',f"State {final['state']}; all arms independently complete: {result['complete_all_arms']}. Same frozen body /20198 head. No automatic promotion.",'','| Arm | old403 safe | exposed174 safe | collisions174 | recovery18 safe | other24 safe | practical marker |','|---|---:|---:|---:|---:|---:|---|']
    for arm,a in arms.items():
        v=a['panels'];lines.append(f"| {arm} | {v['old403']['safe']} | {v['exposed174']['safe']} | {len(v['exposed174']['collision_ids']) if v['exposed174']['verified'] else 'MISSING'} | {v['recovery18']['safe']} | {v['prospective24']['safe']} | {a['practical_marker']} |")
    lines+=['','Original T729 remains FAILED; safe-target exposed174 is incomplete and no expired/consumed case was retried. This engineering continuation only executes original unstarted blocks. A changes the learner target to undiscounted terminal safe-GOAL only. B changes sampling sigma from .2 to .02 on the fixed schedule only. Each compares with the full T727 controls, not a newly selected checkpoint. Full per-ID gains/losses and collisions/timeouts/boundary overlaps are in PAIRED_RESULTS. Complete execution is not algorithmic success. Single training seed and exposed same-map panels do not establish novel algorithms, generalization or journal-level superiority. Conditional recovery is not original-start capability. All failures/models/raw remain local and preserved; remote source/backup is deferred.'];(D/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
    elapsed=time.time()-started;ledger=C.read(C.C.WEEKEND/'LEDGER.json');job=next(j for j in ledger['new_wednesday_experiments'] if j['id']=='T729R2');assert 'final_analysis_seconds' not in job;job['final_analysis_seconds']=elapsed;ledger['science_seconds']+=elapsed;assert ledger['science_seconds']<=180000;C.save(C.C.WEEKEND/'LEDGER.json',ledger)
    C.save(D/'DEFERRED_TRANSPORT.json',dict(state='REMOTE_SOURCE_AND_PRIMARY_BACKUP_DEFERRED_OFFLINE',new_remote_requests=0,charged_transport_seconds=0,all_models_raw_preserved=True))
    file=C.ROOT/'stage/docs/RESEARCH_STATUS.md';file.write_text(f"2026-11-26 T729R2两固定机制对照结束：{final['state']}，完整={result['complete_all_arms']}；详见overnight_20261125_26/t729_partition/PAIRED_RESULTS及FINDINGS，T698保留，无自动下一科学任务。\n\n"+file.read_text())

def main():
    p=C.root_plan();C.save(D/'FINALIZER_STARTED.json',dict(pid=os.getpid(),epoch=time.time(),local_only=True))
    while True:
        props=subprocess.check_output(['systemctl','--user','show',C.UNIT,'-p','MainPID','-p','ActiveState'],text=True)
        if 'MainPID=0' in props and ('ActiveState=inactive' in props or 'ActiveState=failed' in props):break
        if time.time()>=p['absolute_all_stop']-5:subprocess.run(['systemctl','--user','stop',C.UNIT],check=True,timeout=10);break
        time.sleep(3)
    C.stopped();analysis();C.save(D/'FINALIZER_DONE.json',dict(state='STOPPED',network_required=False,no_next_science=True,epoch=time.time()))
    paths=['stage/docs/overnight_20261125_26/t729_partition','stage/experiments/t729_remaining_after_partition','stage/docs/RESEARCH_STATUS.md','stage/docs/weekend_20261120_23/LEDGER.json'];subprocess.run(['git','add','--',*paths],check=True,cwd=C.ROOT);subprocess.run(['git','commit','-m','Save complete offline objective and sampling mechanism comparison'],check=True,cwd=C.ROOT)

if __name__=='__main__':
    try:main()
    except BaseException:C.save(D/'FINALIZER_FAILURE.json',dict(error=traceback.format_exc(),all_local_preserved=True,epoch=time.time()));raise
