"""Complete five-case skill diagnostic, no promotion of oracle timings."""
from pathlib import Path
import importlib.util,os,subprocess,time,traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t758_final_control',HERE/'run.py')
C=importlib.util.module_from_spec(s);s.loader.exec_module(C)

def main():
    p=C.protocol();C.save(C.DOC/'FINALIZER_STARTED.json',dict(pid=os.getpid(),epoch=time.time()))
    while time.time()<p['absolute_all_stop']-10:
        v=subprocess.check_output(['systemctl','--user','show',C.UNIT,'-p','MainPID','-p','ActiveState'],text=True)
        if (C.OUT/'SEALED.json').exists() and 'MainPID=0' in v and 'ActiveState=active' not in v:break
        time.sleep(1)
    C.stopped();C.verify(p,True);assert C.read(C.OUT/'SEALED.json')['state']=='COMPLETE'
    import t758_runtime as R
    folder=C.OUT/'diagnostic';assert C.read(folder/'audit.json')['state']=='PASS'
    rows=R.rows(folder);fresh=[r for r in rows if not r['exact']];assert len(fresh)==5 and len(rows)==7
    results=[]
    for row in fresh:
        a=R.load_fresh(row);job=row['request']['job'];point=job['diagnostic_first']
        assert row['loaded_model_sha256']==p['case_models'][job['id']]['sha256']
        results.append(dict(id=job['id'],safe=R.safe(row),collision=row['collision'],timeout=row['timeout'],boundary=row['field_boundary'],
            remaining_m=row['remaining_m'],switch_seconds=float(a['native_counts'][:point].sum()*.002),
            recovery_seconds=float(a['native_counts'][point:].sum()*.002),switch_decision=point,
            complete_actual_prefix_equals_baseline=True,path=row['path'],sha256=row['sha256'],
            original_control_reused_by_SHA=job['diagnostic_prefix_reference'],timing_manifest=p['case_models'][job['id']]))
    cost=C.read(C.OUT/'LEDGER.json')['totals'];assert cost['physics']<=p['max_physics'] and cost['commands']<=p['max_commands']
    assert cost['science_seconds']+180<2400 and cost['audit_seconds']<600
    tally=dict(safe=sum(r['safe'] for r in results),collision=sum(r['collision'] for r in results),
        timeout=sum(r['timeout'] for r in results),boundary=sum(r['boundary'] for r in results),n=5)
    paired=dict(state='VERIFIED_COMPLETE',tally=tally,cases=results,costs=cost,
        hindsight_invocation_NOT_deployment=True,not_one_single_policy_score=True,original_models_unchanged=True,
        no_expert_labels=True,no_next_leadtime_search=True,old403_source7='retained original T754, not measured for oracle invocation',
        remote='DEFERRED',transport=0,new_learning=0,new_geometry=0)
    C.save(C.DOC/'PAIRED_RESULTS.json',paired)
    text=(f'T758五个早碰撞prefix统一1s-lead诊断完成：safe={tally["safe"]}/5、collision={tally["collision"]}/5、'
        f'timeout={tally["timeout"]}、boundary={tally["boundary"]}；全部5fresh+2实际exact及完整独立audit通过。'
        '固定神经权重、每项唯一回溯时点、原horizon；不代表可部署风险selector、泛化新样本或单一policy分数，不扫leadtime。\n')
    (C.DOC/'FINDINGS.md').write_text(text);status=C.ROOT/'stage/docs/RESEARCH_STATUS.md';status.write_text('2026-11-27 '+text+'\n'+status.read_text())
    C.save(C.DOC/'FINALIZER_DONE.json',dict(state='DONE',epoch=time.time(),all_scientific_processes_exited=True,
        input_count=len(p['inputs']),SHA_mismatches=0,stat_mismatches=0,new_native=0,new_optimizer=0,
        finalizer_and_postreview_upper_once180=True,remote='DEFERRED',transport=0))
    registry=C.read(C.WEEK/'STUDY_REGISTRY.json')
    for item in registry['studies']:
        if item['id']=='T758_FIVE_EARLY_COLLISION_SKILL_QUALIFICATION':item.update(state='VERIFIED_COMPLETE',actual=cost)
    C.save(C.WEEK/'STUDY_REGISTRY.json',registry)
    subprocess.run(['git','add','--',str(C.DOC/'PAIRED_RESULTS.json'),str(C.DOC/'FINDINGS.md'),str(C.DOC/'FINALIZER_DONE.json'),str(status),str(C.WEEK/'STUDY_REGISTRY.json')],check=True)
    subprocess.run(['git','commit','-m','Record all-five early-collision recovery qualification'],check=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'FINALIZER_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
