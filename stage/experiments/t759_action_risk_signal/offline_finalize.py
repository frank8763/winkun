"""Binary short-window risk contrast; never a navigation-success score."""
from pathlib import Path
import importlib.util,os,subprocess,time,traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t759_final_control',HERE/'run.py')
C=importlib.util.module_from_spec(s);s.loader.exec_module(C)

def main():
    p=C.protocol();C.save(C.DOC/'FINALIZER_STARTED.json',dict(pid=os.getpid(),epoch=time.time()))
    while time.time()<p['absolute_all_stop']-10:
        v=subprocess.check_output(['systemctl','--user','show',C.UNIT,'-p','MainPID','-p','ActiveState'],text=True)
        if (C.OUT/'SEALED.json').exists() and 'MainPID=0' in v and 'ActiveState=active' not in v:break
        time.sleep(1)
    C.stopped();C.verify(p,True);assert C.read(C.OUT/'SEALED.json')['state']=='COMPLETE'
    import t759_runtime as R
    folder=C.OUT/'diagnostic';assert C.read(folder/'audit.json')['state']=='PASS'
    rows=R.rows(folder);fresh=[r for r in rows if not r['exact']];assert len(fresh)==10 and len(rows)==12
    results=[]
    for row in fresh:
        a=R.load_fresh(row);job=row['request']['job'];first=job['diagnostic_first'];risk=bool(row['collision'] or row['field_boundary'])
        fulfilled=bool(row['risk_window_fulfilled'] or row['original_MDP_native_terminal']);assert fulfilled
        after_ticks=int(a['native_counts'][first:].sum());assert after_ticks<=1000
        results.append(dict(id=job['id'],parent_id=job['parent_id'],group=job['risk_group'],delta=job['risk_delta'],
            contact=bool(row['collision']),recorded_endpoint_boundary=bool(row['field_boundary']),risk_event=int(risk),
            completed2s_window=bool(row['risk_window_fulfilled']),native_terminal=bool(row['original_MDP_native_terminal']),
            native_goal=bool(row['success']),actual_intervention_seconds=after_ticks*.002,
            terminal_remaining_m=row['remaining_m'],first_executed_command=a['actions'][first].tolist(),
            first_normal_raw=a['raw_actions'][first].tolist(),owns_single_hold=int(a['ownership'].sum())==1,
            path=row['path'],sha256=row['sha256']))
    pairs=[]
    parents=list(dict.fromkeys(r['parent_id'] for r in results))
    for parent in parents:
        pair=[r for r in results if r['parent_id']==parent];assert len(pair)==2
        original=[r for r in fresh if r['request']['job']['parent_id']==parent]
        left=R.load_fresh(original[0]);right=R.load_fresh(original[1]);first=original[0]['request']['job']['diagnostic_first']
        for k in ['states','actions','native_counts','poses','next_poses','hidden_before','history_poses','history_goals','history_times','hold_sha256']:
            assert R.K.same(left[k][:first],right[k][:first]),(parent,k)
        assert R.K.same(left['states'][first],right['states'][first]) and R.K.same(left['hidden_before'][first],right['hidden_before'][first])
        pairs.append(dict(parent_id=parent,group=pair[0]['group'],minus_risk=pair[0]['risk_event'],plus_risk=pair[1]['risk_event'],
            label_contrast=pair[0]['risk_event']!=pair[1]['risk_event'],commands_differ=not R.K.same(left['actions'][first],right['actions'][first]),
            matched_actual_prefix_and_owncarry=True))
    train=[r for r in results if r['group']=='train_qualification'];validation=[r for r in results if r['group']=='validation_qualification']
    gate=bool({r['risk_event'] for r in train}=={0,1} and any(r['label_contrast'] and r['group']=='train_qualification' for r in pairs))
    costs=C.read(C.OUT/'LEDGER.json')['totals'];assert costs['physics']<=p['max_physics'] and costs['commands']<=p['max_commands']
    assert costs['science_seconds']+180<2400 and costs['audit_seconds']<600
    result=dict(state='VERIFIED_COMPLETE',cases=results,paired=pairs,train_risk_labels=[r['risk_event'] for r in train],
        validation_risk_labels=[r['risk_event'] for r in validation],risk_signal_qualification=gate,
        second_learner_admitted=False,zero_risk_is_only2s_normal_continuation_not_task_success=True,
        field_boundary_resolution='recorded hold endpoints only; contact native substep flags',
        costs=costs,new_learning=0,new_geometry=0,remote='DEFERRED',transport=0,
        next='calibration/action-support protocol required before any learner' if gate else 'reject this fixed local risk-label learning admission; no dose/time sweep')
    C.save(C.DOC/'PAIRED_RESULTS.json',result)
    message=(f'T759动作风险信号资格完成：train事件={result["train_risk_labels"]}、validation={result["validation_risk_labels"]}，'
        f'预声明局部风险对比门={gate}。10fresh+2实际exact/完整audit通过，0学习。'
        '两秒风险事件非导航成功，验证组不用于拟合，不扫幅度/leadtime/seed。\n')
    (C.DOC/'FINDINGS.md').write_text(message);status=C.ROOT/'stage/docs/RESEARCH_STATUS.md';status.write_text('2026-11-27 '+message+'\n'+status.read_text())
    C.save(C.DOC/'FINALIZER_DONE.json',dict(state='DONE',epoch=time.time(),all_scientific_processes_exited=True,
        input_count=len(p['inputs']),SHA_mismatches=0,stat_mismatches=0,new_native=0,new_optimizer=0,
        finalizer_and_postreview_upper_once180=True,remote='DEFERRED',transport=0))
    registry=C.read(C.WEEK/'STUDY_REGISTRY.json')
    for item in registry['studies']:
        if item['id']=='T759_ACTION_CONDITIONAL_RISK_SIGNAL':item.update(state='VERIFIED_COMPLETE',actual=costs)
    C.save(C.WEEK/'STUDY_REGISTRY.json',registry)
    subprocess.run(['git','add','--',str(C.DOC/'PAIRED_RESULTS.json'),str(C.DOC/'FINDINGS.md'),str(C.DOC/'FINALIZER_DONE.json'),str(status),str(C.WEEK/'STUDY_REGISTRY.json')],check=True)
    subprocess.run(['git','commit','-m','Record fixed local action-risk signal qualification'],check=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'FINALIZER_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
