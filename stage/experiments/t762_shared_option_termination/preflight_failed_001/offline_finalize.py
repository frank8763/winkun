"""One-shot saved-results review after actual science exits, no new policy."""
from pathlib import Path
import importlib.util,os,subprocess,time,traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t762_final_metadata_controller',HERE/'run.py');C=importlib.util.module_from_spec(s);s.loader.exec_module(C)

def main():
    p=C.protocol();C.save(C.DOC/'FINALIZER_STARTED.json',dict(pid=os.getpid(),epoch=time.time()))
    while time.time()<p['absolute_all_stop']-10:
        v=subprocess.check_output(['systemctl','--user','show',C.UNIT,'-p','MainPID,ActiveState'],text=True)
        if (C.OUT/'SEALED.json').exists() and 'MainPID=0' in v and 'ActiveState=active' not in v:break
        time.sleep(1)
    C.stopped();C.verify(p,True);assert C.read(C.OUT/'SEALED.json')['state']=='COMPLETE'
    import t762_runtime as R
    folder=C.OUT/'mask';assert C.read(folder/'audit.json')['state']=='PASS'
    rr=[r for r in R.rows(folder) if not r['exact']];assert len(rr)==4
    prior=C.read(C.WEEK/'t761/PAIRED_RESULTS.json');parentp=C.read(C.ROOT/'stage/runs/t761_shared_native_transfer/protocol.json');parentp.update(C.read(parentp['_study_data']['path']))
    wires=[__import__('json').loads(x) for x in R.gzip.decompress((C.ROOT/'stage/runs/t761_shared_native_transfer/latched/cases.jsonl.gz').read_bytes()).decode().splitlines()]
    parents={r['job_id']:r for r in [R.decode_row(w,parentp) for w in wires] if not r['exact']};details=[]
    for r in rr:
        a=R.load_fresh(r);old=parents[r['job_id']];b=R.load_fresh(old)
        for k in ['initial_native_integration','scene_sha256','task_goal_xy']:assert R.K.same(a[k],b[k])
        assert R.K.same(a['states'][0],b['states'][0])
        mode=a['gate_mode'];first=R.np.flatnonzero(b['gate_mode']);length=min(len(a['states']),len(b['states']));actiondiff=R.np.flatnonzero(R.np.any(a['actions'][:length]!=b['actions'][:length],axis=1));modediff=R.np.flatnonzero(a['gate_mode'][:length]!=b['gate_mode'][:length])
        result=dict(id=r['job_id'],latched_safe=R.safe(old),mask_safe=R.safe(r),latched_collision=old['collision'],mask_collision=r['collision'],mask_timeout=r['timeout'],mask_boundary=r['field_boundary'],mask_remaining_m=r['remaining_m'],mask_recovery_seconds=float((mode*a['native_counts']*.002).sum()),mask_entries=int(a['gate_entries'][-1]),first_action_divergence=int(actiondiff[0]) if len(actiondiff) else None,first_mode_divergence=int(modediff[0]) if len(modediff) else None,mask_path=r['path'],mask_sha256=r['sha256'],latched_path=old['path'],latched_sha256=old['sha256'])
        if len(first):
            k=int(first[0]);result.update(first_parent_mode=k,prefix_states_through_entry_equal=R.K.same(a['states'][:k+1],b['states'][:k+1]),prefix_carries_through_entry_equal=R.K.same(a['hidden_before'][:k+1],b['hidden_before'][:k+1]),prefix_actions_through_entry_equal=R.K.same(a['actions'][:k+1],b['actions'][:k+1]),first_entry_both_modes_true=bool(a['gate_mode'][k] and b['gate_mode'][k]))
            result['matched_prefix_qualification']=all(result[k] for k in ['prefix_states_through_entry_equal','prefix_carries_through_entry_equal','prefix_actions_through_entry_equal','first_entry_both_modes_true'])
        else:
            fields=['states','actions','native_counts','next_states','poses','next_poses','hidden_before','gate_mode'];result['inactive_arrays_equal']={k:R.K.same(a[k],b[k]) for k in fields};result['matched_prefix_qualification']=all(result['inactive_arrays_equal'].values())
        details.append(result)
    gain=next(r for r in details if r['id']=='T761_layout0_sector0')
    fidelity=all(r['matched_prefix_qualification'] for r in details)
    supported=bool(fidelity and gain['latched_safe'] and not gain['mask_safe'] and gain['first_mode_divergence'] is not None)
    falsified=bool(gain['mask_safe'])
    costs=C.read(C.OUT/'LEDGER.json')['totals'];assert costs['physics']<=p['max_physics'] and costs['commands']<=p['max_commands'];assert costs['science_seconds']+180<3000 and costs['audit_seconds']<1000
    result=dict(state='VERIFIED_COMPLETE',cases=details,latched_safe=prior['arms']['latched']['total_safe'],mask_safe=sum(r['mask_safe'] for r in details),latched_collisions=prior['arms']['latched']['collisions'],mask_collisions=sum(r['mask_collision'] for r in details),matched_prefix_fidelity=fidelity,sustained_execution_local_hypothesis_supported=supported,necessity_hypothesis_falsified_by_mask_success=falsified,prior_latched_results_reused_not_rerun=True,conditional_diagnostic_after_T761_outcomes=True,new_holdout=False,new_learning=0,new_geometry_fit=0,new_model_tensors=0,unique_tensor_bytes=2945672,model=p['models']['mask'],immutable_pack=p['immutable_base_pack'],costs=costs,remote='DEFERRED',transport=0,limitations=['same four consumed T761 cases; post-result diagnostic','one geometry family and one gained sector0 case','T754 already had related exposed termination ablation','no broad generalization, learned termination, novelty or universal forgetting claim'])
    C.save(C.DOC/'PAIRED_RESULTS.json',result)
    message=f'T762共享容量termination机制诊断完成：priorlatched={result["latched_safe"]}/4、mask={result["mask_safe"]}/4；碰撞{result["latched_collisions"]}/{result["mask_collisions"]}，prefixfidelity={fidelity}，持续执行局部假设支持={supported}，mask也成功反证={falsified}。T761原样复用不重跑；事后条件诊断非新holdout/新learning/通用遗忘解决。\n'
    (C.DOC/'FINDINGS.md').write_text(message);status=C.ROOT/'stage/docs/RESEARCH_STATUS.md';status.write_text('2026-11-28 '+message+'\n'+status.read_text())
    C.save(C.DOC/'FINAL_CHECK.json',dict(state='VERIFIED_COMPLETE_ALL_SCIENCE_STOPPED',input_count=len(p['inputs']),SHA_mismatches=0,stat_mismatches=0,finalizer_still_writing=True,new_native=0,new_learning=0))
    registry=C.read(C.WEEK/'STUDY_REGISTRY.json')
    for item in registry['studies']:
        if item['id']=='T762_SHARED_OPTION_TERMINATION_DIAGNOSTIC':item.update(state='VERIFIED_COMPLETE',actual=costs)
    C.save(C.WEEK/'STUDY_REGISTRY.json',registry);C.save(C.DOC/'FINALIZER_DONE.json',dict(state='DONE',pid=os.getpid(),epoch=time.time(),new_native=0,new_optimizer=0,finalreview_upper180_once=True,remote='DEFERRED'))
    subprocess.run(['git','add','--',str(C.DOC/'PAIRED_RESULTS.json'),str(C.DOC/'FINDINGS.md'),str(C.DOC/'FINAL_CHECK.json'),str(C.DOC/'FINALIZER_DONE.json'),str(C.WEEK/'STUDY_REGISTRY.json'),str(status)],check=True);subprocess.run(['git','commit','-m','Record matched shared-capacity termination diagnostic'],check=True)

if __name__=='__main__':
    try:main()
    except BaseException:C.save(C.DOC/'FINALIZER_FAILURE.json',dict(epoch=time.time(),error=traceback.format_exc(),originals_preserved=True));raise
