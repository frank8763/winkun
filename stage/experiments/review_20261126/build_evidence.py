"""Metadata-only Stage retrospective. No models imported, no native or learning."""
from pathlib import Path
import datetime, fcntl, gzip, hashlib, json, os, subprocess, time

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'stage/runs/review_20261126'
DOC=ROOT/'stage/docs/review_20261126'
SOURCES={}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def source(path):
    p=ROOT/path if not Path(path).is_absolute() else Path(path)
    value=sha(p);key=str(p)
    if key in SOURCES:assert SOURCES[key]==value
    SOURCES[key]=value
    return p

def read(path):return json.loads(source(path).read_text())
def save(path,data):
    assert not path.exists(),str(path)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')

def cases(folder):
    folder=ROOT/folder
    assert read(folder/'audit.json')['state']=='PASS'
    summary=read(folder/'summary.json');assert summary['state']=='COMPLETE'
    with gzip.open(source(folder/'cases.jsonl.gz'),'rt') as f:rows=[json.loads(x) for x in f]
    return [r for r in rows if not r.get('exact')],summary

def metric(panel):
    valid=panel.get('verified',False) and panel.get('audit')=='PASS'
    return dict(status='verified' if valid else 'missing',safe=panel.get('safe') if valid else None,
                total=panel.get('total'),collision=len(panel['collision_ids']) if valid else None)

def main():
    started=time.time();DOC.mkdir(exist_ok=True)
    if OUT.exists():assert (DOC/'METADATA_PARSE_FAILURE_001.json').exists() and not (OUT/'EVIDENCE.json').exists()
    else:OUT.mkdir()
    for unit in ['stage-t732.service','stage-t733.service','stage-t734.service','stage-t732-postmortem.service',
                 'stage-t732-offline-finalizer.service','stage-t733-offline-finalizer.service','stage-t734-offline-finalizer.service']:
        text=subprocess.check_output(['systemctl','--user','show',unit,'-p','MainPID','-p','ActiveState'],text=True)
        assert 'MainPID=0' in text and ('ActiveState=inactive' in text or 'ActiveState=failed' in text)
    last=read('stage/runs/t734_critic_first_td3/SEALED.json')
    assert last['all_scientific_processes_stopped'] and last['helper_stopped']
    assert all(not Path('/proc',str(pid)).exists() for pid in last['scientific_pids']+[1385871,1385873,1385925])
    protocol=dict(scope='targeted retrospective; not exhaustive original chat/experiment review',max_seconds=300,
                  max_bytes=16*2**20,new_native=0,new_gradients=0,new_optimizer=0,new_model_forward=0,
                  original_files_readonly=True,epoch=started)
    if not (OUT/'protocol.json').exists():save(OUT/'protocol.json',protocol)
    lock=(ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    comparisons=[]
    paths={name:f'stage/docs/day_20261125/{name.lower()}/PAIRED_RESULTS.json' for name in ['T724','T726','T727']}
    data={name:read(path) for name,path in paths.items()}
    reference=data['T724'];b0={}
    for name,panel in reference['panels'].items():
        if panel['B0_safe'] is None:continue
        ids=(set(panel['success_ids'])-set(panel['gained_vs_B0']))|set(panel['lost_vs_B0'])
        assert len(ids)==panel['B0_safe'];b0[name]=ids
    comparisons.append(dict(study='B0',capacity='T694 frozen GRU64/parent plus 20198-parameter MLP head',
                            old403=dict(status='verified',safe=len(b0['old403']),total=403),
                            exposed174=dict(status='verified',safe=len(b0['exposed174']),total=174,collision=reference['panels']['exposed174']['B0_collision']),
                            prospective24=dict(status='verified',safe=len(b0['prospective24']),total=24),
                            task_scope='all existing panels exposed; historical reference'))
    mc=read('stage/docs/overnight_20261124_25/t721/PAIRED_RESULTS.json')
    for label,arm in [('T721_GAE',mc['arms']['gae95']),('T721_MC',mc['arms']['mc1'])]:
        row=dict(study=label,capacity='same 20198-parameter head; body/GRU frozen',formal_Actor_Value_each=48)
        for k,panel in arm['panels'].items():
            row[k]=metric(panel)
            if k in b0:row[k].update(gained_vs_B0=len(set(panel['success_ids'])-b0[k]),lost_vs_B0=len(b0[k]-set(panel['success_ids'])))
        comparisons.append(row)
    for label,a in data.items():
        row=dict(study=label,capacity='same 20198-parameter head; body/GRU frozen',formal_Actor_Value_each=48)
        for k,panel in a['panels'].items():
            row[k]=metric(panel)
            if panel['gained_vs_B0'] is not None:row[k].update(gained_vs_B0=len(panel['gained_vs_B0']),lost_vs_B0=len(panel['lost_vs_B0']))
        comparisons.append(row)
    cont=read('stage/docs/overnight_20261125_26/t729_partition/PAIRED_RESULTS.json')
    for label,a in cont['arms'].items():
        comparisons.append(dict(study='T729_'+label,capacity='same 20198-parameter head; body/GRU frozen',
                                overall_complete=a['complete_all_panels'],**{k:metric(v) for k,v in a['panels'].items()}))
    for label in ['T732','T734']:
        a=read(f'stage/docs/day_20261126/{label.lower()}/PAIRED_RESULTS.json')
        comparisons.append(dict(study=label,capacity='from-scratch full 32258-parameter MLP; NO recurrent model',
                                forgetting_comparison_valid=False,**{k:metric(v) for k,v in a['panels'].items()}))
    # A single compact policy's complementary suites can be combined by identity,
    # never a union of the successful outcomes of several policies.
    compact1,m1=cases('stage/runs/t703_projected_local/new_proj8')
    compact2,m2=cases('stage/runs/t711_fresh_starts/new_compact')
    assert m1['model']==m2['model'];source(m1['model']['path']);assert sha(m1['model']['path'])==m1['model']['sha256']
    target,tm=cases('stage/runs/t734_critic_first_td3/final_exposed174');by={r['job_id']:r for r in target};rows=compact1+compact2
    assert len(rows)==len({r['job_id'] for r in rows})==len(by)==174
    assert {r['job_id'] for r in rows}==set(by)
    for row in rows:
        for key in ['initial_native_integration','task_goal_xy','scene_sha256']:
            assert row['array_hashes'][key]==by[row['job_id']]['array_hashes'][key]
    compact_known=read('stage/docs/day_20261123/t703/FINDINGS.json')
    assert next(x for x in compact_known['rows'] if x['block']=='known_proj8')['lost403']==0
    compact_safe={r['job_id'] for r in rows if r['success'] and not r['collision'] and not r.get('field_boundary',False)}
    comparisons.insert(1,dict(study='T703_same_policy_composite',capacity='fixed projected 1737 centers; 157684 added bytes +2621976 shared parent; not MLP head',
                              old403=dict(status='verified',safe=403,total=403),
                              exposed174=dict(status='verified_composite',safe=len(compact_safe),total=174,collision=sum(r['collision'] for r in rows)),
                              pair_initial_native_scene_goal_hashes=True,no_new_physics=True))
    selected=read('stage/docs/day_20261124/t716/FIXED_ASSIGNMENT.json');sched=read('stage/experiments/t732_full_network_td3/task_schedule_draft.json')
    training=set(sched['training_ids']);development=set(sched['validation_ids']);target18=training|development
    assert len(training)==12 and len(development)==6
    source_inventory=[]
    for row in selected['rows']:
        if row['id'] not in training:continue
        teacher=row['teacher'];assert teacher['complete'] and teacher['success'] and not teacher['collision']
        assert sha(source(teacher['path']))==teacher['sha256'] and row['initial_scene_native_goal_exact']
        source_inventory.append(dict(id=row['id'],teacher_policy_hash=teacher['policy_hash'],producer=row['assigned_teacher'],source=teacher['path'],sha256=teacher['sha256']))
    assert len(source_inventory)==12
    for row in comparisons:
        if row['study']=='T703_same_policy_composite':ids=compact_safe
        elif row['study']=='T721_MC':ids=set(mc['arms']['mc1']['panels']['exposed174']['success_ids'])
        elif row['study'] in data:ids=set(data[row['study']]['panels']['exposed174']['success_ids'])
        else:continue
        row['original_train12']=len(ids&training);row['original_dev6']=len(ids&development)
    limitations={
        'T668':dict(status='verified_negative',conditional_safe=2,total=4,source='stage/docs/weekend_20261120_23/t668/FINDINGS.md'),
        'T709':dict(status='verified_negative',old403_safe=386,broader224_safe=95,source='stage/docs/day_20261123/t709/FINDINGS.md'),
        'T714':dict(status='verified_negative',success_arm_acquired18=3,self_arm_acquired18=5,source='stage/docs/day_20261124/t714/FINDINGS.md'),
        'T715':dict(status='failed_partial',final_fresh_panel='missing',source='stage/docs/day_20261124/t715/FINDINGS.md'),
        'T716':dict(status='verified_negative',conditional_safe=5,total=18,source='stage/docs/day_20261124/t716/FINDINGS.md'),
        'T719':dict(status='verified_negative',original18=8,conditional18=4,source='stage/docs/day_20261124/t719/FINDINGS.md'),
        'T723':dict(status='failed_independent_audit',consolidation_effect='missing',source='stage/docs/day_20261125/t723/FINDINGS.md'),
        'T699_original':dict(status='failed_independent_audit',plain_summary='provisional only; never restore expired audit',source='stage/docs/overnight_20261122_23/FINAL_REPORT.json')}
    for v in limitations.values():source(v['source'])
    for path in ['stage/docs/weekend_20261120_23/t698/FINDINGS.md','stage/docs/day_20261123/t703/PLAN.md',
                 'stage/docs/day_20261123/t704/FINDINGS.md','stage/docs/day_20261125/t727_postmortem/FINDINGS.md',
                 'stage/docs/day_20261125/t728/FINDINGS.md','stage/docs/day_20261125/t725/DIAGNOSTIC_RESULT.json',
                 'stage/docs/day_20261126/t732_postmortem/FINDINGS.md','stage/docs/day_20261126/t734/FINDINGS.md']:
        source(path)
    for label,path in [('B0','stage/runs/t717_onpolicy_recovery/initial_sigma.pt.gz'),
                       ('T698','stage/runs/t698_cross_representation_success/fit/proposal.pt.gz')]:source(path)
    ledger=json.loads((ROOT/'stage/docs/weekend_20261120_23/LEDGER.json').read_text())
    save(OUT/'BUDGET_SNAPSHOT.json',ledger);source(OUT/'BUDGET_SNAPSHOT.json')
    used=sum(p.stat().st_size for p in (ROOT/'stage/runs').rglob('*') if p.is_file())
    remaining={k:cap-ledger[k] for k,cap in [('physics',1500000000),('commands',45000),('science_seconds',180000),('audit_seconds',18000)]}
    result=dict(state='COMPLETE_METADATA_REVIEW',comparisons=comparisons,limitations=limitations,
                retained_T698=dict(core=398,core_total=407,supplementary_distinct=14,total_distinct=412,capacity_expanded=True),
                source_inventory_training12=source_inventory,source_policies=len({r['teacher_policy_hash'] for r in source_inventory}),
                split=dict(training_ids=sorted(training),development_ids=sorted(development),all_previously_exposed=True),
                resource=dict(remaining_campaign=remaining,runs_bytes_observed=used,admission_margin_remaining=int(9.5*2**30)-128*2**20-used,
                              learning_stop='2026-11-26 17:00 Asia/Shanghai',native_stop='2026-11-26 20:15 Asia/Shanghai',all_stop='2026-11-26 21:00 Asia/Shanghai'),
                reading_scope='targeted milestone docs, final metadata/audits, same-policy composite and 12 training source SHA; not all original chats or all historical experiments',
                no_new_physics=True,no_model_forward=True,no_gradients=True,no_optimizer=True,epoch=time.time())
    save(OUT/'EVIDENCE.json',result)
    for path,h in SOURCES.items():assert sha(path)==h
    save(OUT/'SOURCE_SHA.json',SOURCES)
    assert time.time()-started<300
    save(OUT/'DONE.json',dict(state='COMPLETE',sources_checked=len(SOURCES),elapsed_seconds=time.time()-started,
                              new_native=0,new_model_forward=0,new_gradients=0,new_optimizer=0))
    rows=['| 模型 | 旧403安全 | 新174安全 | 新174碰撞 | 解释 |','|---|---:|---:|---:|---|']
    for row in comparisons:
        old=row.get('old403',{}).get('safe');new=row.get('exposed174',{}).get('safe');col=row.get('exposed174',{}).get('collision')
        rows.append(f"| {row['study']} | {old if old is not None else '缺测/未安排'} | {new if new is not None else '缺测'} | {col if col is not None else '缺测'} | {row['capacity']} |")
    (DOC/'EVIDENCE_TABLE.md').write_text('# 2026-11-26 核心证据\n\n'+'\n'.join(rows)+'\n\n数值来自最终审计元数据；完整来源与SHA在stage/runs/review_20261126。T703是同一policy互补任务面板合并，不是跨policy拼成功。T732/T734从零旧能力未建立，不能当遗忘比较。T729安全目标臂缺测保持缺测。全部是已曝光同图任务；没有训练种子复现或未知地图结论。\n')
    print(json.dumps(dict(state='COMPLETE',source_count=len(SOURCES),elapsed_seconds=time.time()-started,table_rows=len(comparisons),new_native=0,new_optimizer=0)))

if __name__=='__main__':main()
