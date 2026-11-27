"""Separately source-pinned metadata finalizer, no model or native execution."""
from pathlib import Path
import hashlib,importlib.util,json,os,subprocess,sys,time,traceback
HERE=Path(__file__).resolve().parent
assert len(sys.argv)==2 and hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==sys.argv[1]
s=importlib.util.spec_from_file_location('t760_metadata_final_control',HERE/'run.py')
C=importlib.util.module_from_spec(s);s.loader.exec_module(C)

def main():
    start=time.time();p=C.protocol();C.save(C.DOC/'FINALIZER_STARTED.json',dict(pid=os.getpid(),epoch=start,
        own_source_sha256=sys.argv[1],separately_pinned_metadata_only=True))
    while time.time()<p['absolute_all_stop']-10:
        v=subprocess.check_output(['systemctl','--user','show',C.UNIT,'-p','MainPID','-p','ActiveState'],text=True)
        if (C.OUT/'SEALED.json').exists() and 'MainPID=0' in v and 'ActiveState=active' not in v:break
        time.sleep(1)
    C.previous();C.stopped(C.UNIT);C.stopped('stage-t760-preflight.service');C.stopped('stage-t760-helper-test.service')
    seal=C.read(C.OUT/'SEALED.json');assert seal['state']=='COMPLETE' and seal['all_scientific_processes_stopped']
    ids=seal['scientific_pids']+[C.read(C.OUT/'DRIVER_STARTED.json')['pid']];assert all(not Path('/proc',str(i)).exists() for i in ids)
    C.guard(p,True);assert C.read(C.OUT/'audit.json')['state']=='PASS'
    roles={role:C.read(C.OUT/(role+'_summary.json')) for role in ['live','shadow','independent']}
    assert all(v['state']=='PASS' and not Path('/proc',str(v['pid'])).exists() for v in roles.values())
    assert roles['live']['cases']==roles['independent']['cases']==436 and roles['shadow']['cases']==2
    assert len({v['content_hash'] for v in roles.values()})==1
    assert C.read(C.OUT/'shadow_redgreen.json')['state']=='PASS'
    actual=C.read(C.OUT/'LEDGER.json')['totals']
    assert all(v==dict(before=1,after=1) for v in actual['construction_actual_events'].values())
    assert actual['science_seconds']+300<6000 and actual['audit_seconds']<6000
    tensor=roles['live']['unique_tensor_bytes'];assert tensor==2945672
    result=dict(state='VERIFIED_COMPLETE_EXACT_SHARED_INFERENCE',roles=roles,
        unique_tensor_bytes=tensor,previous_dual_tensor_bytes=5567648,reduction_bytes=5567648-tensor,
        reduction_fraction=(5567648-tensor)/5567648,original_normal_tensor_bytes=2779660,
        increase_over_original_normal_bytes=tensor-2779660,original_fixed_capacity=False,
        standalone_model=p['shared_model'],serialized_bytes=Path(p['shared_model']['path']).stat().st_size,
        original_weights_and_geometry_not_needed_at_inference=True,exact_common_tensor_storage_aliases=True,
        forward_scope='normalization_encoder_GRU_once; common compatibility arithmetic still two original readouts',
        all436existing_observation_sequences_bitwise=True,new_native=0,new_optimizer=0,new_navigation_successes=0,
        new_learning_mechanism=False,new_algorithm_originality=False,engineering_control_evidence_only=True,
        costs=actual,finalizer_and_postreview_upper_once=300,remote='DEFERRED',transport=0,originals_deleted=0)
    C.save(C.DOC/'SHARED_INFERENCE_RESULTS.json',result)
    report=(f'T760共享推理一致性核验完成：全部436条既有观测序列、两组完整逐字节输出/记忆/gate核验通过，'
        f'实际唯一张量{tensor:,}B（原双模型5,567,648B，减少{100*result["reduction_fraction"]:.2f}%）；'
        '独立模型包不再依赖原两checkpoint或geometry文件。编码器/GRU每步一次，但共同兼容读出仍分支各算。'
        f'live测时shared/dual={roles["live"]["ratio_shared_over_old"]:.4f}，independent={roles["independent"]["ratio_shared_over_old"]:.4f}，'
        '实际测时范围为actorstep，不是native速度/新导航能力。仍比原normal多166,012B，非原固定容量/新算法/普遍抗遗忘。\n')
    (C.DOC/'FINDINGS.md').write_text(report)
    C.save(C.DOC/'FINAL_CHECK.json',dict(state='ALL_SCIENCE_DRIVER_HELPER_EXITED_FINALIZER_WRITING',
        input_count=len(p['inputs']),SHA_mismatches=0,stat_mismatches=0,alive_scientific_PIDs=[],
        own_source_sha256=sys.argv[1],separate_metadata_source_after_registration=True,new_native=0,new_optimizer=0))
    status=C.ROOT/'stage/docs/RESEARCH_STATUS.md';status.write_text('2026-11-27 '+report+'\n'+status.read_text())
    registry=C.read(C.WEEK/'STUDY_REGISTRY.json')
    for v in registry['studies']:
        if v['id']=='T760_EXACT_SHARED_BACKBONE':v.update(state='VERIFIED_COMPLETE_ENGINEERING_EQUIVALENCE',actual=actual)
    C.save(C.WEEK/'STUDY_REGISTRY.json',registry)
    C.save(C.DOC/'FINALIZER_DONE.json',dict(state='DONE',pid=os.getpid(),epoch=time.time(),metadata_seconds=time.time()-start,
        source_sha256=sys.argv[1],new_native=0,new_optimizer=0,remote='DEFERRED',transport=0))
    subprocess.run(['git','add','--',str(C.DOC/'SHARED_INFERENCE_RESULTS.json'),str(C.DOC/'FINDINGS.md'),str(C.DOC/'FINAL_CHECK.json'),str(C.DOC/'FINALIZER_DONE.json'),str(status),str(C.WEEK/'STUDY_REGISTRY.json')],check=True)
    subprocess.run(['git','commit','-m','Record complete standalone shared inference equivalence and actual costs'],check=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'FINALIZER_FAILURE.json',dict(epoch=time.time(),error=traceback.format_exc(),originals_preserved=True));raise
