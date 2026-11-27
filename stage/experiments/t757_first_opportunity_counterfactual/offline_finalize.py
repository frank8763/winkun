"""Report one retrospective invocation after all native/driver/helper exits."""
from pathlib import Path
import importlib.util,os,subprocess,time,traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t757_final_control',HERE/'run.py')
C=importlib.util.module_from_spec(s);s.loader.exec_module(C)

def main():
    p=C.protocol();C.save(C.DOC/'FINALIZER_STARTED.json',dict(pid=os.getpid(),epoch=time.time()))
    while time.time()<p['absolute_all_stop']-10:
        props=subprocess.check_output(['systemctl','--user','show',C.UNIT,'-p','MainPID','-p','ActiveState'],text=True)
        if (C.OUT/'SEALED.json').exists() and 'MainPID=0' in props and 'ActiveState=active' not in props:break
        time.sleep(1)
    C.stopped();C.verify(p,True);sealed=C.read(C.OUT/'SEALED.json');assert sealed['state']=='COMPLETE',sealed
    import t757_runtime as R
    folder=C.OUT/'diagnostic';assert C.read(folder/'audit.json')['state']=='PASS'
    rows=R.rows(folder);fresh=[r for r in rows if not r['exact']];assert len(fresh)==1 and len(rows)==2
    row=fresh[0];a=R.load_fresh(row);first=p['jobs'][0]['diagnostic_first']
    assert not a['gate_mode'][:first].any() and a['gate_mode'][first:].all()
    result=dict(id=row['job_id'],safe=R.safe(row),collision=row['collision'],timeout=row['timeout'],boundary=row['field_boundary'],
        remaining_m=row['remaining_m'],first_switch_decision=first,first_switch_seconds=float(a['native_counts'][:first].sum()*.002),
        recovery_seconds=float(a['native_counts'][first:].sum()*.002),original_horizon_steps=p['jobs'][0]['case']['step_cap'],
        original_control_reused_by_SHA=p['jobs'][0]['diagnostic_prefix_reference'],exact_replay_pass=True,
        actual_prefix_and_owncarry_bytewise_equal=True,model=p['models']['diagnostic'],path=row['path'],sha256=row['sha256'],
        diagnostic_NOT_deployment=True,independent_generalization=False,teacher_labels=False)
    costs=C.read(C.OUT/'LEDGER.json')['totals'];assert costs['physics']<=p['max_physics'] and costs['commands']<=p['max_commands']
    assert costs['science_seconds']+180<2000 and costs['audit_seconds']<600
    paired=dict(state='VERIFIED_COMPLETE',result=result,costs=costs,original_old403_source7='unchanged_T754_candidate_retained_not_test_of_diagnostic_gate',
        interpretation='fixed recovery solves this one excluded prefix' if result['safe'] else 'fixed recovery failed at this one first opportunity',
        do_not_expand_radius_or_change_times=True,remote='DEFERRED',transport=0,new_learning=0,new_geometry=0)
    C.save(C.DOC/'PAIRED_RESULTS.json',paired)
    text=(f'T757固定首次机会反事实完成：safe={result["safe"]}、collision={result["collision"]}、timeout={result["timeout"]}、boundary={result["boundary"]}；'
        f'从原reset真实复现前{first}决策/61.6s物理与owncarry前缀后，仅诊断性绕过support一次，恢复持续{result["recovery_seconds"]:.3f}s。'
        '完整native+exact+独立audit通过；不是部署选择器/泛化验收/专家标签，不自动扩大半径或扫时刻。\n')
    (C.DOC/'FINDINGS.md').write_text(text)
    status=C.ROOT/'stage/docs/RESEARCH_STATUS.md';status.write_text('2026-11-27 '+text+'\n'+status.read_text())
    C.save(C.DOC/'FINALIZER_DONE.json',dict(state='DONE',epoch=time.time(),all_scientific_processes_exited=True,
        locked_input_count=len(p['inputs']),SHA_mismatches=0,stat_mismatches=0,new_native=0,new_optimizer=0,
        finalizer_and_postreview_upper_once180_within_science2000=True,remote='DEFERRED',transport=0))
    registry=C.read(C.WEEK/'STUDY_REGISTRY.json')
    for item in registry['studies']:
        if item['id']=='T757_FIXED_FIRST_OPPORTUNITY_COUNTERFACTUAL':item.update(state='VERIFIED_COMPLETE',actual=costs)
    C.save(C.WEEK/'STUDY_REGISTRY.json',registry)
    subprocess.run(['git','add','--',str(C.DOC/'PAIRED_RESULTS.json'),str(C.DOC/'FINDINGS.md'),str(C.DOC/'FINALIZER_DONE.json'),str(status),str(C.WEEK/'STUDY_REGISTRY.json')],check=True)
    subprocess.run(['git','commit','-m','Record fixed first-opportunity recovery counterfactual'],check=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'FINALIZER_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
