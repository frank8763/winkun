"""Local stdlib finalizer; compare new reset branch to fixed audited controls."""
from pathlib import Path
import hashlib,json,os,subprocess,time,traceback
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'stage/runs/t738_adam_transition';DOC=ROOT/'stage/docs/day_20261126/t738';UNIT='stage-t738.service'
def read(p):return json.loads(Path(p).read_text())
def save(p,x):
    tmp=Path(str(p)+'.writing');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def main():
    p=read(OUT/'protocol.json');save(DOC/'FINALIZER_STARTED.json',dict(pid=os.getpid(),epoch=time.time(),network_required=False))
    while True:
        state=subprocess.check_output(['systemctl','--user','show',UNIT,'-p','MainPID','-p','ActiveState'],text=True)
        if 'MainPID=0' in state and ('ActiveState=inactive' in state or 'ActiveState=failed' in state):break
        if time.time()>p['absolute_all_stop']-30:
            subprocess.run(['systemctl','--user','stop',UNIT],check=True,timeout=15);break
        time.sleep(3)
    started=time.time();final=read(OUT/'FINAL_REPORT.json');driver=read(OUT/'DRIVER_STARTED.json')
    assert final['all_scientific_processes_stopped'] and final['helper_stopped']
    assert all(not Path('/proc',str(pid)).exists() for pid in final['scientific_pids']+[driver['pid']])
    ref=p['_input_manifest'];assert sha(ref['path'])==ref['sha256'];inputs=read(ref['path']);assert all(sha(f)==h for f,h,*_ in inputs)
    if '_study_data' in p:
        ref=p['_study_data'];assert sha(ref['path'])==ref['sha256'];p.update(read(ref['path']))
    folder=OUT/'reset_actor_adam';sm=read(folder/'summary.json') if (folder/'summary.json').exists() else {}
    audit=read(folder/'audit.json') if (folder/'audit.json').exists() else {}
    ta=read(OUT/'train/audit.json') if (OUT/'train/audit.json').exists() else {}
    fit=read(OUT/'train/FIT.json') if (OUT/'train/FIT.json').exists() else {}
    old=read(ROOT/'stage/docs/day_20261126/t736/PAIRED_RESULTS.json')
    proxy=read(ROOT/'stage/runs/t737_frozen_proxy_drift/ANALYSIS.json')
    verified=sm.get('state')=='COMPLETE' and audit.get('state')=='PASS'
    complete=final['state']=='COMPLETE' and ta.get('state')=='PASS' and verified
    baseline=set(old['panels']['bc']['success_ids']);control=set(old['panels']['first_rl']['success_ids']);ss=set(sm.get('success_ids',[]))
    panel=dict(verified=verified,total=12,safe=sm.get('success') if verified else None,
        success_ids=sorted(ss) if verified else None,collision_ids=sm.get('collision_ids') if verified else None,
        timeout_ids=sm.get('timeout_ids') if verified else None,boundary_ids=sm.get('boundary_ids') if verified else None,
        lost_vs_BC=sorted(baseline-ss) if verified else None,gained_vs_BC=sorted(ss-baseline) if verified else None,
        gained_vs_retained_Adam=sorted(ss-control) if verified else None,lost_vs_retained_Adam=sorted(control-ss) if verified else None)
    result=dict(state=final['state'],complete_all_panels=complete,training_audit=ta.get('state','MISSING'),panel=panel,
        BC_control=old['panels']['bc'],retained_Adam_control=old['panels']['first_rl'],
        retained_Adam_final_proxy={k:proxy[k] for k in ['policy_loss_after','demo_loss_after','combined_loss_after','augmented_sample_KL','sample_clip_fraction']},
        reset_Adam_post_step=fit.get('fit',{}).get('post_step_measurements'),
        only_variable='Actor_Adam_state_at_BC_to_RL_transition',formal_Actor_each=4,formal_Value_each=4,preflight_each=1,
        old_T735_state='FAILED_UNCHANGED',old_control_training_audit='MISSING_UNCHANGED',
        shared_first24_behavior_data_not_independent_training_seed=True,exposed_training_starts_only=True,
        fixed_final_step=4,no_old403_or_full174_claim=True,no_automatic_model_promotion=True,retained='T698',
        cost=read(OUT/'LEDGER.json'),epoch=time.time())
    save(DOC/'PAIRED_RESULTS.json',result)
    text=['# T738 Actor Adam transition control','',f"State {final['state']}; complete {complete}; reset final safe {panel['safe']}/12.",'',
        '| checkpoint | safe/12 | collision | timeout |','|---|---:|---:|---:|',
        f"| original BC (T736 audited) | {len(baseline)} | {len(old['panels']['bc']['collision_ids'])} | {len(old['panels']['bc']['timeout_ids'])} |",
        f"| retain BC Adam, original4step (T736 audited) | {len(control)} | {len(old['panels']['first_rl']['collision_ids'])} | {len(old['panels']['first_rl']['timeout_ids'])} |",
        f"| reset Actor Adam, new4step | {panel['safe']} | {len(panel['collision_ids']) if verified else 'MISSING'} | {len(panel['timeout_ids']) if verified else 'MISSING'} |",'',
        'Original control behavior is audited; T735 independent training reconstruction remains missing. New branch has its own live/shadow/independent update accounting. Shareddata/single seed and exposed12starts do not establish generalization or resolve old403 forgetting. Reset changes moment/preconditioner/bias-correction clock together; it is one optimizer-state intervention, not an invented algorithm. All originals and T698 retained, no automatic next experiment.']
    (DOC/'FINDINGS.md').write_text('\n'.join(text)+'\n')
    ledger=read(ROOT/'stage/docs/weekend_20261120_23/LEDGER.json');entry=next(x for x in ledger['new_thursday_experiments'] if x['id']=='T738')
    assert 'final_analysis_seconds' not in entry;elapsed=time.time()-started;assert elapsed<180
    entry['final_analysis_seconds']=elapsed;ledger['science_seconds']+=elapsed;assert ledger['science_seconds']<=180000
    save(ROOT/'stage/docs/weekend_20261120_23/LEDGER.json',ledger)
    status=ROOT/'stage/docs/RESEARCH_STATUS.md';status.write_text(f"2026-11-26 T738仅ActorAdam状态重置对照结束：{final['state']}，完整={complete}，BC8/12→原保留Adam0/12→新reset"+str(panel['safe'])+"/12；完整参数/数据/4epoch不变，见t738/PAIRED_RESULTS。原T735训练audit缺测不改，不冒称遗忘已解决或泛化；T698保留，无自动下一科学任务。\n\n"+status.read_text())
    save(DOC/'DEFERRED_TRANSPORT.json',dict(state='OFFLINE_DEFERRED',new_remote_requests=0,charged_transport_seconds=0,originals_deleted=0))
    save(DOC/'FINALIZER_DONE.json',dict(state='STOPPED',actual_science_driver_helper_workers_exit=True,
        input_count=len(inputs),SHA_mismatches=0,network_required=False,no_next_science=True,epoch=time.time()))

if __name__=='__main__':
    try:main()
    except BaseException:save(DOC/'FINALIZER_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
