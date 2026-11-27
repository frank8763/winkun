"""Wait for actual exits, verify immutable inputs, summarize geometry only."""
from pathlib import Path
import importlib.util, json, os, subprocess, time, traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t753_geometry_finalizer',HERE/'run.py')
C=importlib.util.module_from_spec(s); s.loader.exec_module(C)


def main():
    p=C.protocol(); start=time.time()
    C.save(C.DOC/'FINALIZER_STARTED.json',dict(pid=os.getpid(),epoch=start))
    while time.time()<p['absolute_all_stop']-10:
        result=subprocess.run(['systemctl','--user','show',C.UNIT,'-p','ActiveState','-p','MainPID'],capture_output=True,text=True)
        if (C.OUT/'SEALED.json').exists() and 'MainPID=0' in result.stdout and 'ActiveState=active' not in result.stdout: break
        time.sleep(1)
    C.stopped(); C.verify(p,True)
    report=C.read(C.OUT/'FINAL_REPORT.json'); assert report['state']=='COMPLETE'
    audit=C.read(C.OUT/'audit.json'); assert audit['state']=='PASS'
    roles={name:C.read(C.OUT/(name+'.json')) for name in ['live','shadow','independent']}
    calls=[json.loads(line) for line in (C.OUT/'construction_calls.jsonl').read_text().splitlines()]
    assert len(calls)==6
    for name in roles: assert [x['phase'] for x in calls if x['role']==name]==['BEFORE','AFTER']
    r=roles['live']; qualified=r['qualified']
    result=dict(state='VERIFIED_GEOMETRY_ONLY',complete=True,qualified=qualified,protected_cases=r['protected_cases'],
        protected_decisions=r['protected_decisions'],nearest_squared=r['nearest_squared'],radii_float32=r['radii_float32'],
        rejection=r['rejection'],new_native=0,new_ability='NOT_EVALUATED',old403_fresh='NOT_EVALUATED',
        model_sharing='NOT_IMPLEMENTED_CONSERVATIVE_DUAL_MODELS',next_native_study='NOT_REGISTERED_NOT_LAUNCHED',
        all_roles_audited=True,learning_counters=dict(Actor=0,Value=0,optimizer=0,closed_form_each_role=1),
        costs=C.read(C.OUT/'LEDGER.json')['totals'])
    if qualified:
        result['baseline_path_activations']=[dict(id=x['id'],protected=x['protected'],gate=x['baseline_path_gate'])
            for x in r['row_stats'] if any(z['active_decisions'] for z in x['baseline_path_gate'])]
    C.save(C.DOC/'PAIRED_RESULTS.json',result)
    text=('T753完成三角色零仿真接管几何资格核验。'+
        ('所有固定中心可与受保护历史分离，实际可执行gate在全部受保护决策上关闭。' if qualified else '固定设计不满足资格，停止整条候选，不删中心或调整半径。')+
        '\n\n这只是有限已曝光历史的入口资格；没有新导航能力或旧403真实原生保持结论。完整native与匹配消融未注册、未启动；共享骨干仍未实现。\n')
    (C.DOC/'FINDINGS.md').write_text(text)
    status=C.ROOT/'stage/docs/RESEARCH_STATUS.md'
    status.write_text(f'2026-11-27 T753零native接管资格COMPLETE：qualified={qualified}，保护{r["protected_cases"]}完整成功历史/{r["protected_decisions"]}决策；三角色构造/audit完成、Actor/Value/optimizer/native均0。不是能力或fresh old403结论；下一native未注册，见weekend_20261127_29/t753/FINDINGS。\n\n'+status.read_text())
    C.save(C.DOC/'FINALIZER_DONE.json',dict(state='STOPPED',all_actual_science_driver_helper_exited=True,
        inputs=len(C.read(p['_input_manifest']['path'])),SHA_mismatches=0,new_native=0,network_requests=0,epoch=time.time()))
    files=[str(C.DOC/'PAIRED_RESULTS.json'),str(C.DOC/'FINDINGS.md'),str(C.DOC/'FINALIZER_DONE.json'),str(status)]
    subprocess.run(['git','add','--',*files],check=True)
    subprocess.run(['git','commit','-m','Record finite protected initiation qualification without native claim'],check=True)


if __name__=='__main__':
    try: main()
    except BaseException:
        C.save(C.DOC/'FINALIZER_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
