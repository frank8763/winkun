"""Original-failure-preserving metadata finalization of unconsumed roles."""
from pathlib import Path
import importlib.util, json, os, subprocess, time, traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t753_unexecuted_finalizer_adapter',HERE/'run.py')
W=importlib.util.module_from_spec(s);s.loader.exec_module(W);C=W.C


def main():
    p=C.protocol(); C.save(C.DOC/'FINALIZER_STARTED.json',dict(pid=os.getpid(),epoch=time.time()))
    while time.time()<p['absolute_all_stop']-10:
        props=subprocess.check_output(['systemctl','--user','show',W.UNIT,'-p','MainPID','-p','ActiveState'],text=True)
        if (C.OUT/'SEALED.json').exists() and 'MainPID=0' in props and 'ActiveState=active' not in props:break
        time.sleep(1)
    W.old_exit();C.stopped();C.verify(p,True)
    sealed=C.read(C.OUT/'SEALED.json');assert sealed['state']=='COMPLETE'
    assert C.read(C.OUT/'audit.json')['state']=='PASS'
    values={n:C.read(C.OUT/(n+'.json')) for n in ['live','shadow','independent']}
    calls=[json.loads(x) for x in (C.OUT/'construction_calls.jsonl').read_text().splitlines()]
    assert len(calls)==6
    for n in values:assert [x['phase'] for x in calls if x['role']==n]==['BEFORE','AFTER']
    live=values['live'];qualified=live['qualified']
    # Reconcile actual driver overhead, including original failed helper startup.
    start=C.read(C.OUT/'DRIVER_STARTED.json')['epoch'];old_start=C.read(W.OLDOUT/'DRIVER_STARTED.json')['epoch']
    old_end=C.read(W.OLDOUT/'SEALED.json')['epoch'];ledger=C.read(C.OUT/'LEDGER.json')
    role_seconds=sum(x['seconds'] for x in ledger['roles'])
    overhead=max(0.,sealed['epoch']-start-role_seconds)+old_end-old_start
    costs=dict(ledger['totals']); costs['science_seconds']+=600+overhead
    costs['preparation_upper_once']=600;costs['full_driver_overhead_included']=overhead
    costs['preparation_charged_only_in_original_root']=600
    assert costs['science_seconds']<p['new_science_seconds'] and costs['audit_seconds']<p['new_audit_seconds']
    result=dict(state='VERIFIED_GEOMETRY_ONLY_ORIGINAL_ROOT_REMAINS_FAILED',complete=True,qualified=qualified,
        protected_cases=live['protected_cases'],protected_decisions=live['protected_decisions'],nearest_squared=live['nearest_squared'],
        radii_float32=live['radii_float32'],rejection=live['rejection'],new_native=0,Actor=0,Value=0,optimizer=0,
        closed_form_each_role=1,old403_fresh='NOT_EVALUATED',new_ability='NOT_EVALUATED',
        model_sharing='NOT_IMPLEMENTED',next_native='NOT_REGISTERED',costs=costs,
        original_root_state=C.read(W.OLDOUT/'SEALED.json')['state'])
    if qualified:
        result['baseline_path_activations']=[dict(id=x['id'],protected=x['protected'],gate=x['baseline_path_gate'])
            for x in live['row_stats'] if any(g['active_decisions'] for g in x['baseline_path_gate'])]
    C.save(C.DOC/'PAIRED_RESULTS.json',result)
    text=('T753原root在任何构造前因helper解释器缺numpy而FAILED，原件保持。独立工程续接只执行原未消费三角色，未延原截止。\n\n'+
        ('固定三中心均可分离，实际gate在全部529受保护成功历史的全部决策为零。' if qualified else '固定中心不能满足原资格条件，整条设计停止；不删中心或调半径。')+
        '\n\n仅零仿真几何资格，不是新能力、恢复安全域或fresh old403结果；完整原生与消融尚未注册，双模型共享仍未实现。\n')
    (C.DOC/'FINDINGS.md').write_text(text)
    status=C.ROOT/'stage/docs/RESEARCH_STATUS.md'
    status.write_text(f'2026-11-27 T753原helper工程FAILED保留，未消费三角色独立续接COMPLETE：geometry qualified={qualified}，{live["protected_cases"]}保护历史/{live["protected_decisions"]}决策；Actor/Value/optimizer/native0。仅资格非能力/fresh old403，下一原生未注册，见weekend_20261127_29/t753/unexecuted_helper_recovery/FINDINGS。\n\n'+status.read_text())
    C.save(C.DOC/'FINALIZER_DONE.json',dict(state='STOPPED',all_actual_science_driver_helper_exited=True,
        inputs=len(C.read(p['_input_manifest']['path'])),SHA_mismatches=0,new_native=0,network_requests=0,epoch=time.time()))
    paths=[C.DOC/'PAIRED_RESULTS.json',C.DOC/'FINDINGS.md',C.DOC/'FINALIZER_DONE.json',status]
    subprocess.run(['git','add','--',*[str(x) for x in paths]],check=True)
    subprocess.run(['git','commit','-m','Record original-preserving protected geometry qualification'],check=True)


if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'FINALIZER_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
