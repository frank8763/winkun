"""One local completion analysis; no next experiment or network action."""
from pathlib import Path
import importlib.util, json, os, subprocess, time, traceback
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('t735_postflight_controller',HERE/'run.py')
C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)

def main():
    p=C.root_plan();D=C.DOC;O=C.OUT
    C.save(D/'FINALIZER_STARTED.json',dict(pid=os.getpid(),epoch=time.time(),network_required=False))
    while True:
        props=subprocess.check_output(['systemctl','--user','show',C.UNIT,'-p','MainPID','-p','ActiveState'],text=True)
        if 'MainPID=0' in props and ('ActiveState=inactive' in props or 'ActiveState=failed' in props):break
        if time.time()>p['absolute_all_stop']-30:
            subprocess.run(['systemctl','--user','stop',C.UNIT],check=True,timeout=15);break
        time.sleep(3)
    C.stopped();started=time.time();C.verify(p,force=True)
    final=C.read(O/'FINAL_REPORT.json');panels={}
    control=C.read(C.ROOT/'stage/docs/day_20261125/t724/PAIRED_RESULTS.json')
    mc=C.read(C.ROOT/'stage/docs/overnight_20261124_25/t721/PAIRED_RESULTS.json')
    for name in ['old403','exposed174','prospective24']:
        folder=O/name;sm=C.read(folder/'summary.json') if (folder/'summary.json').exists() else {}
        au=C.read(folder/'audit.json') if (folder/'audit.json').exists() else {}
        valid=sm.get('state')=='COMPLETE' and au.get('state')=='PASS'
        ref=control['panels'][name];rs=set(ref['success_ids'])
        b0=(rs-set(ref['gained_vs_B0']))|set(ref['lost_vs_B0'])
        ss=set(sm.get('success_ids',[]))
        panels[name]=dict(verified=valid,state=sm.get('state','MISSING'),audit=au.get('state','MISSING'),
            total=len(p['panels'][name]['jobs']),safe=sm.get('success') if valid else None,
            success_ids=sorted(ss) if valid else None,collision_ids=sm.get('collision_ids') if valid else None,
            timeout_ids=sm.get('timeout_ids') if valid else None,boundary_ids=sm.get('boundary_ids') if valid else None,
            B0_safe=len(b0),gained_vs_B0=sorted(ss-b0) if valid else None,lost_vs_B0=sorted(b0-ss) if valid else None,
            MC_safe=mc['arms']['mc1']['panels'][name]['safe'])
    sm=C.read(O/'train/summary.json') if (O/'train/summary.json').exists() else {}
    au=C.read(O/'train/audit.json') if (O/'train/audit.json').exists() else {}
    complete=final['state']=='COMPLETE' and sm.get('state')=='COMPLETE' and au.get('state')=='PASS' and all(v['verified'] for v in panels.values())
    fresh=panels['exposed174'];ss=set(fresh['success_ids'] or []);subsets={}
    for label,key in [('train12','training_ids'),('development6','validation_ids')]:
        subsets[label]=dict(total=len(p[key]),safe=len(ss&set(p[key])) if fresh['verified'] else None,
            success_ids=sorted(ss&set(p[key])) if fresh['verified'] else None)
    acquisition=complete and subsets['train12']['safe']>=9 and subsets['development6']['safe']>=3 and fresh['safe']>=102 and len(fresh['collision_ids'])<=41
    joint=acquisition and len(panels['old403']['lost_vs_B0'])<=4
    result=dict(state=final['state'],complete_all_panels=complete,acquisition_gate=bool(acquisition),joint_marker=bool(joint),
        model=sm.get('model'),training_audit=au.get('state','MISSING'),panels=panels,subsets=subsets,
        formal_Actor_Adam_each=304,formal_Value_Adam_each=48,preflight_Actor_each=2,preflight_Value_each=1,
        trainable_parameters=87780,deployment_tensor_bytes=2783560,train_GRU=True,full_BPTT=True,
        BC_then_own_RL_with_decaying_executed_demo_loss=True,old_task_loss=False,
        no_algorithm_novelty_claim=True,all_panels_exposed_same_map=True,not_single_factor=True,
        cost=C.read(O/'LEDGER.json'),retained='T698',no_automatic_promotion_or_next_science=True,epoch=time.time())
    C.save(D/'PAIRED_RESULTS.json',result)
    lines=['# T735 fixed-capacity plastic acquisition reference','',
        f"State {final['state']}; complete {complete}; acquisition gate {bool(acquisition)}; joint marker {bool(joint)}.",'',
        '| panel | verified | B0 safe | candidate safe | collisions | B0 lost |','|---|---|---:|---:|---:|---:|']
    for name,row in panels.items():
        lines.append(f"| {name} | {row['verified']} | {row['B0_safe']} | {row['safe']} | {len(row['collision_ids']) if row['verified'] else 'MISSING'} | {len(row['lost_vs_B0']) if row['verified'] else 'MISSING'} |")
    lines+=['',str(subsets),'',
        'B0 initialization, unchanged full deployment tensor budget, trainable existing encoder/GRU/readouts. Fixed12 demonstrations then own on-policy feedback. No old loss or old-task acceptance censor. This is an engineering acquisition reference with multiple changes, not DAPG reproduction, causal single-factor proof, or novel forgetting algorithm. All174+24 are exposed same-map tasks. One training seed; exact repeats are audits. All originals and T698 retained. No automatic next study.']
    (D/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
    ledger=C.read(C.C.WEEKEND/'LEDGER.json');entry=next(x for x in ledger['new_thursday_experiments'] if x['id']=='T735')
    assert 'final_analysis_seconds' not in entry
    elapsed=time.time()-started;assert elapsed<180
    entry['final_analysis_seconds']=elapsed;ledger['science_seconds']+=elapsed;assert ledger['science_seconds']<=180000
    C.save(C.C.WEEKEND/'LEDGER.json',ledger)
    C.save(D/'DEFERRED_TRANSPORT.json',dict(state='OFFLINE_DEFERRED',new_remote_requests=0,charged_transport_seconds=0,originals_deleted=0))
    status=C.ROOT/'stage/docs/RESEARCH_STATUS.md'
    status.write_text(f"2026-11-26 T735固定容量全可塑性获取参考结束：{final['state']}、完整={complete}、获取门={bool(acquisition)}、联合标记={bool(joint)}；见day_20261126/t735/PAIRED_RESULTS及FINDINGS。监督+自身闭环RL，非新算法或泛化证明；T698保留，无自动下一科学任务。\n\n"+status.read_text())
    C.save(D/'FINALIZER_DONE.json',dict(state='STOPPED',actual_science_driver_helper_exit=True,network_required=False,no_next_science=True,epoch=time.time()))

if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'FINALIZER_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
