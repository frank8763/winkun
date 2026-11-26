"""Offline stdlib finalizer: true exit, immutable evidence, fixed final actor."""
from pathlib import Path
import hashlib,json,os,subprocess,time,traceback
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'stage/runs/t739_accepted_step';DOC=ROOT/'stage/docs/day_20261126/t739';UNIT='stage-t739.service'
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
    old=read(ROOT/'stage/docs/day_20261126/t736/PAIRED_RESULTS.json');reset=read(ROOT/'stage/docs/day_20261126/t738/PAIRED_RESULTS.json')
    fit=read(OUT/'train/FIT.json') if (OUT/'train/FIT.json').exists() else {};ta=read(OUT/'train/audit.json') if (OUT/'train/audit.json').exists() else {}
    reused=(OUT/'EVALUATION_REUSED.json').exists();folder=OUT/'accepted_step'
    sm=read(folder/'summary.json') if (folder/'summary.json').exists() else {};audit=read(folder/'audit.json') if (folder/'audit.json').exists() else {}
    verified=reused or (sm.get('state')=='COMPLETE' and audit.get('state')=='PASS')
    summary=old['panels']['bc'] if reused else sm
    ss=set(summary.get('success_ids',[]));bc=set(old['panels']['bc']['success_ids']);rs=set(reset['panel']['success_ids'])
    complete=final['state']=='COMPLETE' and ta.get('state')=='PASS' and verified
    accepted=fit.get('fit',{}).get('accepted_Actor');coll=summary.get('collision_ids',[])
    panel=dict(verified=verified,safe=len(ss) if verified else None,total=12,success_ids=sorted(ss) if verified else None,
        collision_ids=coll if verified else None,timeout_ids=summary.get('timeout_ids') if verified else None,
        lost_vs_BC=sorted(bc-ss) if verified else None,gained_vs_BC=sorted(ss-bc) if verified else None,
        gained_vs_T738=sorted(ss-rs) if verified else None,lost_vs_T738=sorted(rs-ss) if verified else None)
    progress=complete and not reused and accepted>0 and len(ss)>=9 and len(coll)==0 and len(bc-ss)<=1
    result=dict(state=final['state'],complete_all_panels=complete,training_audit=ta.get('state','MISSING'),panel=panel,
        BC_control=old['panels']['bc'],T738_control=reset['panel'],accepted_proposals=accepted,fit=fit.get('fit'),
        reused_identical_BC_behavior=reused,local_progress_marker=progress,formal_Actor_each=4,formal_Value_each=4,preflight_each=1,
        only_variable='accepted_Adam_displacement_full_history_loss_and_per_ID_latent_KL',
        old_T735_training_audit='MISSING_UNCHANGED',exposed_training_starts_only=True,
        no_old403_or_full174_claim=True,no_automatic_model_promotion=True,retained='T698',cost=read(OUT/'LEDGER.json'),epoch=time.time())
    save(DOC/'PAIRED_RESULTS.json',result)
    (DOC/'FINDINGS.md').write_text(f"# T739 accepted-step qualification\n\nState {final['state']}; complete {complete}. BC8/12, reset-uncontrolled7/12, guarded {panel['safe']}/12; accepted {accepted}/4 proposals. Reused BC behavior: {reused}.\n\nLocal engineering progress marker: {progress}. All twelve starts are exposed training tasks; this is neither old403 retention nor generalization. The pre-acceptance mechanism already existed in T211/T216; no novel algorithm or monotonic navigation guarantee is claimed. Original FAILED, models, raw and T698 remain unchanged. No automatic next study.\n")
    ledger=read(ROOT/'stage/docs/weekend_20261120_23/LEDGER.json');entry=next(x for x in ledger['new_thursday_experiments'] if x['id']=='T739');assert 'final_analysis_seconds' not in entry
    elapsed=time.time()-started;assert elapsed<180;entry['final_analysis_seconds']=elapsed;ledger['science_seconds']+=elapsed;assert ledger['science_seconds']<=180000;save(ROOT/'stage/docs/weekend_20261120_23/LEDGER.json',ledger)
    status=ROOT/'stage/docs/RESEARCH_STATUS.md';status.write_text(f"2026-11-26 T739接受前更新资格结束：{final['state']}，完整={complete}；BC8/T738reset7/新guard{panel['safe']}of12，接受{accepted}/4，局部推进标记{progress}。仅已曝光12训练起点，非旧403保持/泛化/新算法；全部原件与T698保留，无自动下一项。\n\n"+status.read_text())
    save(DOC/'DEFERRED_TRANSPORT.json',dict(state='OFFLINE_DEFERRED',new_remote_requests=0,charged_transport_seconds=0,originals_deleted=0))
    save(DOC/'FINALIZER_DONE.json',dict(state='STOPPED',actual_science_driver_helper_workers_exit=True,input_count=len(inputs),SHA_mismatches=0,network_required=False,no_next_science=True,epoch=time.time()))
if __name__=='__main__':
    try:main()
    except BaseException:save(DOC/'FINALIZER_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
