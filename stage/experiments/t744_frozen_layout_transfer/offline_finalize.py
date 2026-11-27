"""One-shot frozen transfer aggregation with the registered outcome semantics."""
from pathlib import Path
import importlib.util,json,gzip,hashlib,subprocess,time,os,traceback
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
OUT=ROOT/'stage/runs/t744_frozen_layout_transfer';DOC=ROOT/'stage/docs/day_20261127/t744'
def read(p):return json.loads(Path(p).read_text())
def save(p,v):
    t=Path(str(p)+'.writing');t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def safe(row):
    applies='fullfield_start_pose' in row['request']['job']
    return bool(row['complete'] and row['success'] and not row['collision'] and (not applies or not row.get('field_boundary',False)))
def metric(rows):
    return dict(total=len(rows),safe=sum(safe(r) for r in rows),success_ids=sorted(r['job_id'] for r in rows if safe(r)),
        collisions=sum(r['collision'] for r in rows),timeouts=sum(not r['success'] and not r['collision'] for r in rows),
        applicable_boundaries=sum('fullfield_start_pose' in r['request']['job'] and r.get('field_boundary',False) for r in rows))
def aggregate(candidate,refs):
    ids={r['job_id'] for r in candidate};assert len(ids)==len(candidate)==72
    result={name:metric(value['rows']) for name,value in refs.items()};result['candidate']=metric(candidate)
    baseline={r['job_id']:r for r in refs['compact']['rows']};assert set(baseline)==ids
    aa=set(result['compact']['success_ids']);bb=set(result['candidate']['success_ids'])
    paired=dict(gained=sorted(bb-aa),lost=sorted(aa-bb),net=len(bb)-len(aa))
    layouts={}
    for layout in ['layout1','layout2','layout3']:
        rr=[r for r in candidate if r['request']['job']['layout_id']==layout];assert len(rr)==24
        br=[r for r in refs['compact']['rows'] if r['request']['job']['layout_id']==layout]
        layouts[layout]=dict(candidate=metric(rr),compact=metric(br))
    return result,paired,layouts

def main():
    p=read(OUT/'protocol.json');save(DOC/'FINALIZER_STARTED.json',dict(pid=os.getpid(),epoch=time.time(),network_required=False))
    while True:
        s=subprocess.check_output(['systemctl','--user','show','stage-t744.service','-p','MainPID','-p','ActiveState'],text=True)
        if 'MainPID=0' in s and ('ActiveState=inactive' in s or 'ActiveState=failed' in s):break
        if time.time()>p['absolute_all_stop']-30:
            subprocess.run(['systemctl','--user','stop','stage-t744.service'],check=True,timeout=15);break
        time.sleep(3)
    begin=time.time();spec=importlib.util.spec_from_file_location('t744_final_guard',HERE/'run.py');C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)
    C.stopped();p=C.root_plan();C.verify(p,force=True)
    final=read(OUT/'FINAL_REPORT.json');folder=OUT/'candidate_layout72';e=read(DOC/'REFERENCE_EVIDENCE.json')
    complete=final['state']=='COMPLETE' and (folder/'audit.json').exists() and read(folder/'audit.json')['state']=='PASS'
    results=paired=layouts=None
    if complete:
        rr=[json.loads(x) for x in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines()];rr=[r for r in rr if not r.get('exact')]
        results,paired,layouts=aggregate(rr,e['references'])
        assert results['candidate']['success_ids']==read(folder/'summary.json')['success_ids']
    result=dict(state=final['state'],complete_panel=complete,metrics=results,paired_vs_compact=paired,per_layout=layouts,
        transfer_marker=(paired['net']>0 and results['candidate']['collisions']<=results['compact']['collisions']) if complete else None,
        same_frozen_candidate=True,new_Actor=0,new_Value=0,new_optimizer=0,new_RL=False,
        historical_geometry_panel=True,unconsumed_candidate_panel=True,independent_maps=False,training_seed_replication=False,
        replay50_this_panel='MISSING_NOT_SUBSTITUTED_FROM_DIFFERENT_T714_GEOMETRY',
        old403_source7_reused_from='T743_VERIFIED_RESULTS_CORRECTION',retained='T698',promoted=False,
        cost=read(OUT/'LEDGER.json'),epoch=time.time())
    save(DOC/'PAIRED_RESULTS.json',result)
    lines=['# T744 frozen changed-layout transfer check','',f"Scientific state {final['state']}; complete panel {complete}; transfer marker {result['transfer_marker']}.",'',
        'The frozen T743 candidate is evaluated for the first time on the exact72 conditions from the existing three T713 geometry interventions. Compact/parent/B0 complete existing outcomes are reused by policy identity and all initial scene/native/goal/packet contracts. No model is refitted; no layout, pose, seed, horizon or outcome threshold changes. These are historical exposed layouts, not a newly sampled blind benchmark.', '']
    if complete:
        lines+=['| model | safe/72 | collisions | timeouts | applicable boundary overlap |','|---|---:|---:|---:|---:|']
        for name,m in results.items():lines.append(f"| {name} | {m['safe']} | {m['collisions']} | {m['timeouts']} | {m['applicable_boundaries']} |")
        lines+=['',f"Candidate vs compact gains {len(paired['gained'])}, losses {len(paired['lost'])}, net {paired['net']}. Per-layout counts and every ID are in PAIRED_RESULTS.json."]
    lines+=['','The purpose is to test whether the finite174-task development advantage continues under fixed obstacle changes. No significance claim treats adjacent starts as independent worlds. Replay50 has no matching result on this exact scene panel; T714 test_nominal uses different scene hashes and is explicitly missing here. The complete replay50 result on T743 new174 remains available separately. Old403/source7 are reused from the exact unchanged T743 checkpoint; no new forgetting-training claim. No automatic promotion, method change, or next experiment. All originals/errors remain, remote evidence/source DEFERRED.']
    (DOC/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
    members=[dict(path=str(f),bytes=f.stat().st_size,sha256=sha(f)) for f in OUT.rglob('*') if f.is_file() and f.suffix=='.npz']
    save(DOC/'RESTORE_INDEX.json',dict(state='LOCAL_ORIGINALS_SHA_VERIFIED_REMOTE_DEFERRED',members=members,originals_deleted=0,network_requests=0))
    elapsed=time.time()-begin;assert elapsed<120
    ledger=read(OUT/'LEDGER.json');ledger['final_analysis_seconds']=elapsed;ledger['totals']['science_seconds']+=elapsed;assert ledger['totals']['science_seconds']<=p['new_science_seconds'];save(OUT/'LEDGER.json',ledger)
    status=ROOT/'stage/docs/RESEARCH_STATUS.md'
    status.write_text(f"2026-11-27 T744冻结场景变化验收结束：{final['state']}，完整={complete}、迁移标记={result['transfer_marker']}；全部科学/driver/helper/unit实际退出，锁定输入SHA0变化，0新学习。见day_20261127/t744/FINDINGS/PAIRED_RESULTS；T743原174结果与汇总修正不改，T698保留、remoteDEFERRED、无自动下一科学。\n\n"+status.read_text())
    save(DOC/'FINALIZER_DONE.json',dict(state='STOPPED',all_actual_science_driver_helper_workers_exited=True,input_count=len(p['inputs']),SHA_mismatches=0,native_members=len(members),epoch=time.time(),network_requests=0))
if __name__=='__main__':
    try:main()
    except BaseException:save(DOC/'FINALIZER_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
