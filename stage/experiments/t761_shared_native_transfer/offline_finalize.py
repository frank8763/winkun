"""One-shot results only after all scientific processes and main unit exit."""
from pathlib import Path
import importlib.util,os,subprocess,time,traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t761_final_controller',HERE/'run.py')
C=importlib.util.module_from_spec(s);s.loader.exec_module(C)


def main():
    p=C.protocol();C.save(C.DOC/'FINALIZER_STARTED.json',dict(pid=os.getpid(),epoch=time.time()))
    while time.time()<p['absolute_all_stop']-10:
        v=subprocess.check_output(['systemctl','--user','show',C.UNIT,'-p','MainPID','-p','ActiveState'],text=True)
        if (C.OUT/'SEALED.json').exists() and 'MainPID=0' in v and 'ActiveState=active' not in v:break
        time.sleep(1)
    C.stopped();C.verify(p,True);sealed=C.read(C.OUT/'SEALED.json')
    assert sealed['state']=='COMPLETE',sealed
    import t761_runtime as R
    results={};per={}
    for arm in ['normal','latched']:
        folder=C.OUT/arm;assert C.read(folder/'audit.json')['state']=='PASS'
        rr=[r for r in R.rows(folder) if not r['exact']];assert len(rr)==4
        per[arm]={r['job_id']:r for r in rr};panels={}
        for panel in ['new_layouts']:
            selected=[r for r in rr if r['request']['job']['panel']==panel]
            panels[panel]=dict(n=len(selected),safe=sum(R.safe(r) for r in selected),
                collision=sum(r['collision'] for r in selected),timeout=sum(r['timeout'] for r in selected),
                boundary=sum(r['field_boundary'] for r in selected))
        details=[]
        for r in rr:
            a=R.load_fresh(r);mode=a.get('gate_mode',R.np.zeros(len(a['states']),R.np.uint8))
            details.append(dict(id=r['job_id'],panel=r['request']['job']['panel'],safe=R.safe(r),
                collision=r['collision'],timeout=r['timeout'],boundary=r['field_boundary'],
                remaining_m=r['remaining_m'],recovery_seconds=float((mode*a['native_counts']*.002).sum()),
                recovery_decisions=int(mode.sum()),path=r['path'],sha256=r['sha256']))
        results[arm]=dict(panels=panels,total_safe=sum(R.safe(r) for r in rr),
            collisions=sum(r['collision'] for r in rr),per_id=details,model=p['models'][arm])
    gained=[];lost=[]
    for j in p['jobs']:
        k=j['id'];a=per['normal'][k];b=per['latched'][k]
        aa=R.load_fresh(a);bb=R.load_fresh(b)
        for field in ['initial_native_integration','states','scene_sha256','task_goal_xy']:
            x=aa[field][0] if field=='states' else aa[field];y=bb[field][0] if field=='states' else bb[field]
            assert R.K.same(x,y),('Unmatched initial',k,field)
        if R.safe(b) and not R.safe(a):gained.append(k)
        if R.safe(a) and not R.safe(b):lost.append(k)
    prior=C.read(C.WEEK/'t754/PAIRED_RESULTS.json');old=prior['arms']['latched']
    assert old['old403_safe']==403 and old['source7_safe']==7
    assert C.read(C.WEEK/'t760/SHARED_INFERENCE_RESULTS.json')['standalone_model']['sha256']==p['models']['latched']['sha256']
    gate=bool(len(gained)>len(lost) and not lost and results['latched']['collisions']<=results['normal']['collisions'])
    costs=C.read(C.OUT/'LEDGER.json')['totals'];assert costs['physics']<=p['max_physics'] and costs['commands']<=p['max_commands']
    assert costs['science_seconds']+180<4000 and costs['audit_seconds']<1500
    paired=dict(state='VERIFIED_COMPLETE',arms=results,gained=gained,lost=lost,exploratory_transfer_gate=gate,
        old403_source7=dict(state='PRIOR_DUAL_NATIVE_PLUS_T760_FINITE_EXACT_INFERENCE_NOT_FRESH_SHARED_NATIVE',old403=403,source7=7,
            source=str(C.WEEK/'t754/PAIRED_RESULTS.json'),sha256=C.sha(C.WEEK/'t754/PAIRED_RESULTS.json'),new_native=0),
        costs=costs,limitations=['four fixed prospective scene/start pairs only','one position-radius perturbation family; sector and layout coupled',
            'shared actor166012tensorB above original normal; not equal capacity','known protection corpus exposed','no statistical superiority or universal forgetting claim'],
        new_learning=0,new_geometry=0,remote='DEFERRED',transport=0)
    C.save(C.DOC/'PAIRED_RESULTS.json',paired)
    message=(f'T761独立冻结验证完成：新4项 normal={results["normal"]["total_safe"]}/4、'
        f'latched={results["latched"]["total_safe"]}/4；新增{len(gained)}、丢失{len(lost)}、'
        f'碰撞normal={results["normal"]["collisions"]}/latched={results["latched"]["collisions"]}，'
        f'预声明探索迁移门={gate}。旧403/source7沿用同SHA T754完整审计，无重复原生。'
        '4个新reset均未在现存历史initial/scene/goal元数据出现，四新layout未在历史scene出现；'
        '小规模诊断，不证明普遍泛化。详见PAIRED_RESULTS.json。\n')
    (C.DOC/'FINDINGS.md').write_text(message)
    status=C.ROOT/'stage/docs/RESEARCH_STATUS.md';status.write_text('2026-11-27 '+message+'\n'+status.read_text())
    C.save(C.DOC/'FINAL_CHECK.json',dict(state='VERIFIED_COMPLETE_ALL_SCIENCE_STOPPED',
        SHA_mismatches=0,stat_mismatches=0,input_count=len(p['inputs']),all_scientific_processes_stopped=True,
        finalizer_still_writing_metadata=True,new_native=0,new_learning=0,epoch=time.time()))
    registry=C.read(C.WEEK/'STUDY_REGISTRY.json')
    for item in registry['studies']:
        if item['id']=='T761_SHARED_NATIVE_PROSPECTIVE_VALIDATION':item.update(state='VERIFIED_COMPLETE',actual=costs)
    C.save(C.WEEK/'STUDY_REGISTRY.json',registry)
    C.save(C.DOC/'FINALIZER_DONE.json',dict(state='DONE',epoch=time.time(),remote='DEFERRED',transport=0,
        final_review_upper180_included_within_science4000=True,new_native=0,new_optimizer=0))
    subprocess.run(['git','add','--',str(C.DOC/'PAIRED_RESULTS.json'),str(C.DOC/'FINDINGS.md'),str(C.DOC/'FINAL_CHECK.json'),
        str(C.DOC/'FINALIZER_DONE.json'),str(C.WEEK/'STUDY_REGISTRY.json'),str(status)],check=True)
    subprocess.run(['git','commit','-m','Record frozen prospective option generalization validation'],check=True)


if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'FINALIZER_FAILURE.json',dict(epoch=time.time(),error=traceback.format_exc(),originals_preserved=True));raise
