"""Full paired results after real driver/helper/worker and unit exits."""
from pathlib import Path
import importlib.util, os, subprocess, time, traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t754_actual_stop_finalizer',HERE/'run.py')
C=importlib.util.module_from_spec(s);s.loader.exec_module(C)


def main():
    p=C.protocol();C.save(C.DOC/'FINALIZER_STARTED.json',dict(pid=os.getpid(),epoch=time.time()))
    while time.time()<p['absolute_all_stop']-10:
        properties=subprocess.check_output(['systemctl','--user','show',C.UNIT,'-p','MainPID','-p','ActiveState'],text=True)
        if (C.OUT/'SEALED.json').exists() and 'MainPID=0' in properties and 'ActiveState=active' not in properties:break
        time.sleep(1)
    C.stopped();C.verify(p,True)
    sealed=C.read(C.OUT/'SEALED.json');assert sealed['state']=='COMPLETE'
    import t754_runtime as R
    results={};old=set(p['required403_ids']);source=set(p['source_ids']);new=set(p['new18_ids'])
    normal_safe={r['id'] for r in p['baseline18'] if r['safe']};assert len(normal_safe)==14
    for arm in ['latched','instantaneous']:
        folder=C.OUT/arm;assert C.read(folder/'audit.json')['state']=='PASS'
        rows=[r for r in R.rows(folder) if not r['exact']];assert len(rows)==428
        ids={r['job_id'] for r in rows if R.safe(r)};by={r['job_id']:r for r in rows}
        gain=sorted((ids&new)-normal_safe);lost=sorted(normal_safe-ids)
        coll=[i for i in new if by[i]['collision']]
        results[arm]=dict(state='VERIFIED',old403_safe=len(ids&old),old403_lost=sorted(old-ids),source7_safe=len(ids&source),
            source7_lost=sorted(source-ids),new18_safe=len(ids&new),new18_collisions=len(coll),collision_ids=sorted(coll),
            gained_vs_normal=gain,lost_normal14=lost,
            limited_gate=bool(old<=ids and source<=ids and normal_safe<=ids and len(ids&new)>=15 and not coll),
            prior_T751_two_gains={i:i in ids for i in p['prior_T751_gain_ids']},
            new18_per_id=[dict(id=i,safe=R.safe(by[i]),collision=by[i]['collision'],timeout=by[i]['timeout'],
                boundary=by[i]['field_boundary'],path=by[i]['path'],sha256=by[i]['sha256']) for i in p['new18_ids']],
            model=p['models'][arm])
    ledger=C.read(C.OUT/'LEDGER.json')['totals']
    assert ledger['physics']<=p['max_physics'] and ledger['commands']==p['max_commands']
    assert ledger['science_seconds']<p['new_science_seconds'] and ledger['audit_seconds']<p['new_audit_seconds']
    paired=dict(state='COMPLETE',complete=True,primary='latched',arms=results,costs=ledger,
        matched_ablation='same geometry and frozen weights; only commitment vs instantaneous mask',
        new174_full='NOT_EVALUATED',layout72_full='NOT_EVALUATED',other24_full='NOT_EVALUATED',
        protection_source='exposed normal successful histories, not independent generalization',
        deployment_tensor_bytes=5563220+4428,shared_body=False,Actor=0,Value=0,optimizer=0,new_geometry=0,
        originality='not established; standard option initiation/commitment with finite nonintervention')
    C.save(C.DOC/'PAIRED_RESULTS.json',paired)
    main_result=results['latched'];ablation=results['instantaneous']
    message=(f'T754完整真实原生验收：主臂old403={main_result["old403_safe"]}/403、source7={main_result["source7_safe"]}/7、'
        f'new18={main_result["new18_safe"]}/18、collision={main_result["new18_collisions"]}；有限门={main_result["limited_gate"]}。'
        f'匹配逐步mask：old403={ablation["old403_safe"]}/403、new18={ablation["new18_safe"]}/18、collision={ablation["new18_collisions"]}。\n\n'
        '保护集合已曝光用于构造；新174/布局72/other24未完整新验收。双模型未共享，不声称原固定容量、未知地图泛化或已解决遗忘。T698/T743及所有原始失败保留。\n')
    (C.DOC/'FINDINGS.md').write_text(message)
    status=C.ROOT/'stage/docs/RESEARCH_STATUS.md';status.write_text('2026-11-27 '+message.replace('\n',' ')+'\n\n'+status.read_text())
    C.save(C.DOC/'FINALIZER_DONE.json',dict(state='STOPPED',all_actual_science_driver_helper_workers_exited=True,
        input_count=len(p['inputs']),SHA_mismatches=0,new_native=0,new_learning=0,network_requests=0,epoch=time.time()))
    subprocess.run(['git','add','--',str(C.DOC/'PAIRED_RESULTS.json'),str(C.DOC/'FINDINGS.md'),str(C.DOC/'FINALIZER_DONE.json'),str(status)],check=True)
    subprocess.run(['git','commit','-m','Record complete protected-option paired native results'],check=True)


if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'FINALIZER_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
