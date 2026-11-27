"""One-shot local result and cost report after every scientific process exits."""
from pathlib import Path
import importlib.util,json,gzip,hashlib,subprocess,time,os,traceback
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
OUT=ROOT/'stage/runs/t749_terminal_option_contract';DOC=ROOT/'stage/docs/weekend_20261127_29/t749'
def read(p):return json.loads(Path(p).read_text())
def save(p,v):
    t=Path(str(p)+'.writing');t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def safe(row):
    return bool(row['complete'] and row['success'] and not row['collision'] and
                ('fullfield_start_pose' not in row['request']['job'] or not row.get('field_boundary',False)))

def main():
    p=read(OUT/'protocol.json');save(DOC/'FINALIZER_STARTED.json',dict(pid=os.getpid(),epoch=time.time(),network_required=False))
    while True:
        st=subprocess.check_output(['systemctl','--user','show','stage-t749.service','-p','MainPID','-p','ActiveState'],text=True)
        if 'MainPID=0' in st and ('ActiveState=inactive' in st or 'ActiveState=failed' in st):break
        if time.time()>p['absolute_all_stop']-30:
            subprocess.run(['systemctl','--user','stop','stage-t749.service'],check=True,timeout=15);break
        time.sleep(3)
    started=time.time();spec=importlib.util.spec_from_file_location('t749_final_guard',HERE/'run.py')
    C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)
    C.stopped();p=C.root_plan();C.verify(p,force=True)
    final=read(OUT/'FINAL_REPORT.json');folder=OUT/'approach4';reference=read(DOC/'REFERENCE_EVIDENCE.json')
    baseline=set(reference['safe_ids']);assert len(baseline)==0
    complete=(final['state']=='COMPLETE' and (folder/'summary.json').exists() and
              (folder/'audit.json').exists() and read(folder/'audit.json')['state']=='PASS')
    per_id=[];candidate=None;gained=lost=None;qualified=None
    if complete:
        rr=[json.loads(x) for x in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines()]
        fresh=[x for x in rr if not x.get('exact')]
        assert len(fresh)==len({x['job_id'] for x in fresh})==4 and len(rr)==8
        ids={x['job_id'] for x in fresh if safe(x)};gained=sorted(ids-baseline);lost=sorted(baseline-ids)
        train=set(p['training_ids']);dev=set(p['validation_ids'])
        for row in fresh:
            # Load the verified packed original using the same established decoder.
            import numpy as np
            with np.load(row['path'],allow_pickle=False) as z:
                modes=z['tree_mode'].copy();reasons=z['tree_reason'].copy();counts=z['native_counts'].copy()
            entered=bool(modes.any())
            per_id.append(dict(id=row['job_id'],split='train12' if row['job_id'] in train else 'development6',
                baseline_safe=row['job_id'] in baseline,safe=safe(row),collision=row['collision'],timeout=row['timeout'],
                recovery_ever=entered,entries=int((reasons==1).sum()),recovery_native=int(counts[modes.astype(bool)].sum()),
                recovery_seconds=float(counts[modes.astype(bool)].sum())*.002,
                progress_exits=int((reasons==3).sum()),limit_exits=int((reasons==4).sum()),
                gained=row['job_id'] in gained,lost=row['job_id'] in lost))
        collisions=sum(x['collision'] for x in fresh)
        candidate=dict(state='VERIFIED',safe=len(ids),total=4,collisions=collisions,
            train_safe=len(ids&train),development_safe=len(ids&dev),success_ids=sorted(ids),
            triggered_tasks=sum(x['recovery_ever'] for x in per_id))
        qualified=(len(ids)>=1 and not lost and collisions==0 and
                   any(x['gained'] and x['recovery_ever'] for x in per_id))
    result=dict(state=final['state'],complete=complete,baseline=dict(safe=0,total=4,train_safe=0,development_safe=0,collisions=0),
        candidate=candidate,gained=gained,lost=lost,pilot_qualified=qualified,per_id=per_id,
        old403='NOT_EVALUATED',other14='NOT_EVALUATED',unseen_map='NOT_EVALUATED',new_RL=0,Actor=0,Value=0,optimizer=0,
        fixed_total_capacity=False,retained='T698',promotion=False,no_automatic_next_science=True,remote='DEFERRED',epoch=time.time())
    save(DOC/'PAIRED_RESULTS.json',result)
    lines=['# T749 fixed causal two-policy tree pilot','',f"State {final['state']}; complete {complete}; local qualification {qualified}.",'',
      '| system | safe/4 | train3 | development1 | collisions |','|---|---:|---:|---:|---:|','| frozen T743/T747 target baseline | 0 | 0 | 0 | 0 |']
    if candidate:lines.append(f"| tree T743 + fixed replay50 candidate | {candidate['safe']} | {candidate['train_safe']} | {candidate['development_safe']} | {candidate['collisions']} |")
    else:lines.append('| hybrid | MISSING | MISSING | MISSING | MISSING |')
    lines+=['',f'Paired gained={gained}; lost={lost}.','',
      'This pilot retains the T748 entry predicate and changes only option termination: after handoff the neural recovery policy remains active until the original native terminal event/horizon. No local-progress or duration handback is allowed. It evaluates the four previously failed tasks only. The original14 successful tasks are NOT_EVALUATED under this new tree and cannot be added to this score. Both policies include prior supervised readout changes; there is no new RL or optimizer update here. No old403, independent-map or fixed-capacity retention claim is supported. Frozen normal parameters can still suffer hybrid behavioral loss through wrong recovery activation. All originals, T716 counterevidence, T746 negative result and T698 remain. No next learner or threshold/teacher sweep is launched.']
    (DOC/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
    members=[dict(path=str(f),bytes=f.stat().st_size,sha256=sha(f)) for f in OUT.rglob('*.npz')]
    save(DOC/'RESTORE_INDEX.json',dict(state='LOCAL_ORIGINALS_SHA_VERIFIED_REMOTE_DEFERRED',members=members,network_requests=0,originals_deleted=0))
    elapsed=time.time()-started;assert elapsed<90
    ledger=read(OUT/'LEDGER.json');ledger['final_analysis_seconds']=elapsed;ledger['totals']['science_seconds']+=elapsed
    assert ledger['totals']['science_seconds']<=p['new_science_seconds'];save(OUT/'LEDGER.json',ledger)
    save(DOC/'FINALIZER_DONE.json',dict(state='STOPPED',all_actual_science_driver_helper_workers_exited=True,
        input_count=len(p['inputs']),SHA_mismatches=0,raw_members=len(members),network_requests=0,epoch=time.time()))
    status=ROOT/'stage/docs/RESEARCH_STATUS.md'
    note=f"2026-11-27 T749恢复原生终止合同对照结束：{final['state']}，完整={complete}、局部门={qualified}、safe={candidate['safe'] if candidate else 'MISSING'}/4（原4项全失败），其它14未测。0新学习/RL/optimizer，旧403未测，双模型容量非原fixedcapacity；全部science/driver/helper/unit实际退出，inputSHA0变化、remoteDEFERRED；T698/所有原始失败保留，无自动下一项。见day_20261127/t749/FINDINGS。\n\n"
    status.write_text(note+status.read_text())

if __name__=='__main__':
    try:main()
    except BaseException:
        save(DOC/'FINALIZER_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
