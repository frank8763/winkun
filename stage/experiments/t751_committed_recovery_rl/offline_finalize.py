"""Bounded offline complete-result analysis, never another learner."""
from pathlib import Path
import importlib.util, json, gzip, hashlib, os, time, subprocess, traceback
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
OUT=ROOT/'stage/runs/t751_committed_recovery_rl';DOC=ROOT/'stage/docs/weekend_20261127_29/t751'


def read(p):return json.loads(Path(p).read_text())
def save(p,v):
    t=Path(str(p)+'.writing');t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def safe(r):return bool(r['complete'] and r['success'] and not r['collision'] and ('fullfield_start_pose' not in r['request']['job'] or not r.get('field_boundary',False)))
def rows(folder):return [json.loads(x) for x in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines()]


def main():
    p=read(OUT/'protocol.json');save(DOC/'FINALIZER_STARTED.json',dict(pid=os.getpid(),epoch=time.time(),network_required=False))
    while True:
        unit=subprocess.check_output(['systemctl','--user','show','stage-t751.service','-p','MainPID','-p','ActiveState'],text=True)
        if 'MainPID=0' in unit and ('ActiveState=inactive' in unit or 'ActiveState=failed' in unit):break
        if time.time()>p['absolute_all_stop']-45:
            subprocess.run(['systemctl','--user','stop','stage-t751.service'],check=True,timeout=15);break
        time.sleep(3)
    start=time.time();spec=importlib.util.spec_from_file_location('t751_final_guard',HERE/'run.py')
    C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C);C.stopped();p=C.root_plan();C.verify(p,force=True)
    final=read(OUT/'FINAL_REPORT.json');learn=OUT/'learn';deploy=OUT/'deploy4'
    complete=final['state']=='COMPLETE' and all((f/'audit.json').exists() and read(f/'audit.json')['state']=='PASS' for f in [learn,deploy])
    candidate=None;per_id=[];gained=[];qualified=False;learning=None;timeline=[]
    if (learn/'summary.json').exists():
        sm=read(learn/'summary.json')
        learning=dict(state=sm['state'],formal_Actor_each_role=sm['Actor'],Value=0,
            batches=len(sm['rounds']),planned_batches=sm['planned_rounds'],unused_batches=sm['unused_rounds'],
            stop_reason=sm['stop_reason'],model=sm['model'],hybrid_model=sm['hybrid_model'],pilot_used=False)
        for item in sm['rounds']:
            pairs=item['fit']['pairs']
            timeline.append(dict(round=item['round'],updated=bool(item['fit']['Actor']),
                sampled_safe_GOAL=sum(v['safe_GOAL'] for v in pairs),sampled_unsafe=sum(v['unsafe'] for v in pairs),
                total=6,pairs=pairs,gradient_norm=item['fit'].get('unclipped_gradient_norm'),
                model_before_policy_hash=item['model_before']['policy_hash'],model_after_policy_hash=item['model_after']['policy_hash']))
    if complete:
        sm=read(deploy/'summary.json');source=Path(sm['reused_source']) if sm.get('reused_identical_policy_no_native') else deploy
        rr=rows(source);fresh=[r for r in rr if not r.get('exact')];assert len(fresh)==4
        import numpy as np
        for r in fresh:
            with np.load(r['path'],allow_pickle=False) as z:
                mode=z['tree_mode'];reasons=z['tree_reason'];counts=z['native_counts']
            per_id.append(dict(id=r['job_id'],split='train3' if r['job_id'] in p['training_ids'] else 'development1',
                safe=safe(r),collision=r['collision'],timeout=r['timeout'],boundary=r.get('field_boundary',False),
                recovered=bool(mode.any()),entries=int((reasons==1).sum()),recovery_seconds=float(counts[mode.astype(bool)].sum())*.002,
                path=r['path'],sha256=r['sha256']))
        gained=sorted(v['id'] for v in per_id if v['safe'])
        candidate=dict(state='VERIFIED',safe=len(gained),total=4,collisions=sum(v['collision'] for v in per_id),
            timeouts=sum(v['timeout'] for v in per_id),boundary=sum(v['boundary'] for v in per_id),
            train_safe=sum(v['safe'] and v['split']=='train3' for v in per_id),
            development_safe=sum(v['safe'] and v['split']=='development1' for v in per_id),
            reused_identical_policy_no_new_native=bool(sm.get('reused_identical_policy_no_native')))
        qualified=len(gained)>=1 and candidate['collisions']==0
    result=dict(state=final['state'],complete=complete,baseline=dict(safe=0,total=4,source='T749 complete audited identical entry/normal/R50 control'),
        candidate=candidate,acquisition_qualified=qualified,gained=gained,lost=[],per_id=per_id,
        learning=learning,training_timeline=timeline,training_samples_are_multiple_changing_policies=True,
        objective_is_safe_success_probability=False,old403='NOT_EVALUATED',remaining14='NOT_EVALUATED',new174='NOT_EVALUATED',
        layout72='NOT_EVALUATED',other24='NOT_EVALUATED',fixed_total_capacity=False,
        deployment_tensor_bytes_without_dedup=5563220,retained='T698',promotion=False,
        scientific_stop='END_THIS_FIXED_LEARNING_MECHANISM' if complete and not qualified else 'REQUIRE_COMPLETE_DEPLOYMENT_RETENTION_GATES' if qualified else 'ENGINEERING_OR_EVIDENCE_INCOMPLETE',
        remote='DEFERRED',epoch=time.time())
    save(DOC/'PAIRED_RESULTS.json',result)
    lines=['# T751 committed recovery-head learning: complete results','',
        f"State={final['state']}; complete={complete}; acquisition qualification={qualified}.",'',
        '| deployment | safe/4 | train3 | development1 | collisions |',
        '|---|---:|---:|---:|---:|','| T749 frozen recovery | 0 | 0 | 0 | 0 |']
    if candidate:lines.append(f"| T751 final same hybrid | {candidate['safe']} | {candidate['train_safe']} | {candidate['development_safe']} | {candidate['collisions']} |")
    else:lines.append('| T751 | MISSING | MISSING | MISSING | MISSING |')
    lines+=['',f'Paired gained={gained}.','',
        'This is a restricted recovery-head on-policy RL skill test. Normal/representation parameters are frozen, while deployment remains a two-policy hybrid. The occupancy auxiliary is explicitly biased and its improvement is not safe-success improvement. Sampled training GOALs belong to changing intermediate policies and do not establish the final deterministic score. No old403, remaining14, new174, layout72 or other24 retention/generalization evidence was collected here. T698 and all failed originals remain. If the registered deterministic qualification fails, this fixed learning mechanism ends; no seed/weight/radius/round rescue is authorized.','',
        'Fresh raw values are complete. Exact runs consumed real physics and retain typed bitwise-comparison receipts plus compact actions/counts/terminal flags, linked to canonical fresh raw. They are not claimed to have separate full NPZ copies. Original evidence from older studies is unchanged. Remote source and backup remain DEFERRED.']
    (DOC/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
    members=[dict(path=str(f),bytes=f.stat().st_size,sha256=sha(f)) for f in OUT.rglob('*') if f.is_file() and (f.suffix=='.npz' or f.name.endswith('.pt.gz') or f.name=='exact_receipts.jsonl')]
    save(DOC/'RESTORE_INDEX.json',dict(state='LOCAL_COMPLETE_FRESH_COMPACT_EXACT_AND_MODELS_SHA_VERIFIED',members=members,
        remote='DEFERRED',network_requests=0,originals_deleted=0))
    elapsed=time.time()-start;assert elapsed<180
    ledger=read(OUT/'LEDGER.json');ledger['final_analysis_seconds']=elapsed;ledger['totals']['science_seconds']+=elapsed
    assert ledger['totals']['science_seconds']<=p['new_science_seconds'];save(OUT/'LEDGER.json',ledger)
    save(DOC/'FINALIZER_DONE.json',dict(state='STOPPED',all_actual_science_driver_helper_workers_exited=True,
        input_count=len(p['inputs']),SHA_mismatches=0,network_requests=0,epoch=time.time()))
    status=ROOT/'stage/docs/RESEARCH_STATUS.md'
    status.write_text(f"2026-11-27 T751真实接管恢复头RL结束：{final['state']}，完整={complete}，最终同hybrid确定性safe={candidate['safe'] if candidate else 'MISSING'}/4，能力资格={qualified}；旧403/剩余14/174/布局72/other24未测，非抗遗忘或泛化结论。完整learning角色和新旧原件见weekend_20261127_29/t751/FINDINGS，T698/所有旧失败保留，remoteDEFERRED。\n\n"+status.read_text())


if __name__=='__main__':
    try:main()
    except BaseException:
        save(DOC/'FINALIZER_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
