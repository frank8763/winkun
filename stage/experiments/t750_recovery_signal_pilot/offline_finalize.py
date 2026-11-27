"""Offline signal report only, after the collector, audit and helper exit."""
from pathlib import Path
import importlib.util, json, gzip, hashlib, subprocess, time, os, traceback
ROOT=Path(__file__).resolve().parents[3]; HERE=Path(__file__).resolve().parent
OUT=ROOT/'stage/runs/t750_recovery_signal_pilot'; DOC=ROOT/'stage/docs/weekend_20261127_29/t750'


def read(p): return json.loads(Path(p).read_text())
def save(p,v):
    t=Path(str(p)+'.writing'); t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n'); t.replace(p)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p=read(OUT/'protocol.json')
    save(DOC/'FINALIZER_STARTED.json',dict(pid=os.getpid(),epoch=time.time(),network_required=False))
    while True:
        state=subprocess.check_output(['systemctl','--user','show','stage-t750.service','-p','MainPID','-p','ActiveState'],text=True)
        if 'MainPID=0' in state and ('ActiveState=inactive' in state or 'ActiveState=failed' in state): break
        if time.time()>p['absolute_all_stop']-30:
            subprocess.run(['systemctl','--user','stop','stage-t750.service'],check=True,timeout=15); break
        time.sleep(3)
    start=time.time(); spec=importlib.util.spec_from_file_location('t750_final_guard',HERE/'run.py')
    C=importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
    C.stopped(); p=C.root_plan(); C.verify(p,force=True)
    final=read(OUT/'FINAL_REPORT.json'); folder=OUT/'sampled3'
    complete=final['state']=='COMPLETE' and (folder/'audit.json').exists() and read(folder/'audit.json')['state']=='PASS'
    values=[]; pairs=[]; eligible=False
    if complete:
        from objective import components
        import acquisition_native as RN
        rr=[json.loads(x) for x in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines()]
        fresh=[r for r in rr if not r.get('exact')]; assert len(fresh)==6 and len(rr)==12
        for r in fresh:
            a=RN.Base.C.E.N.S.arrays(r['path'])
            values.append(dict(id=r['job_id'],seed=r['seed'],path=r['path'],sha256=r['sha256'],**components(a,r)))
        for key in p['training_ids']:
            group=[v for v in values if v['id']==key]; assert len(group)==2
            delta=group[0]['return_value']-group[1]['return_value']
            pairs.append(dict(id=key,return_difference=delta,nonconstant=abs(delta)>1e-9,
                safe_GOAL=sum(v['safe_GOAL'] for v in group),unsafe=sum(v['unsafe'] for v in group)))
        assert len(pairs)==3
        eligible=all(v['nonconstant'] for v in pairs)
    result=dict(state=final['state'],complete=complete,
        signal_qualification='AUXILIARY_SIGNAL_EXISTS_ONLY' if eligible else 'NOT_QUALIFIED_OR_MISSING',
        eligible_for_independent_learning_protocol=eligible,training_started=False,
        sampled_safe_GOAL=sum(v['safe_GOAL'] for v in values) if complete else None,
        total_sampled=6 if complete else None,per_peer=values,pairs=pairs,
        deterministic_new_capability='NOT_EVALUATED',old403='NOT_EVALUATED',remaining14='NOT_EVALUATED',
        development1='NOT_EVALUATED',fixed_total_capacity=False,Actor=0,Value=0,optimizer=0,new_RL=0,
        objective_is_safe_success_probability=False,retained='T698',remote='DEFERRED',epoch=time.time())
    save(DOC/'PAIRED_RESULTS.json',result)
    lines=['# T750 frozen recovery sampling qualification','',
        f"Complete={complete}; qualification={result['signal_qualification']}; sampled safe GOAL={result['sampled_safe_GOAL']}/6.",'',
        'This is a zero-update training-condition diagnostic. No sampled result proves a new deterministic policy or old-task retention. The bounded occupancy auxiliary is deliberately non-telescoping and can prefer near-goal timeouts to higher expected safe success. The native objective/physics/horizon is unchanged. An eligible result permits preparation of one independent RL protocol only; pilot samples are excluded from later updates. Failure stops this fixed sampling/objective qualification without sigma/seed/weight rescue.','',
        '| training condition | peer return difference | auxiliary variation | safe GOAL/2 | unsafe/2 |',
        '|---|---:|---|---:|---:|']
    for v in pairs:
        lines.append(f"| {v['id']} | {v['return_difference']:.9g} | {v['nonconstant']} | {v['safe_GOAL']} | {v['unsafe']} |")
    (DOC/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
    save(DOC/'RESTORE_INDEX.json',dict(state='LOCAL_ORIGINALS_SHA_VERIFIED_REMOTE_DEFERRED',
        members=[dict(path=str(f),bytes=f.stat().st_size,sha256=sha(f)) for f in OUT.rglob('*.npz')],originals_deleted=0,network_requests=0))
    elapsed=time.time()-start; assert elapsed<90
    ledger=read(OUT/'LEDGER.json'); ledger['final_analysis_seconds']=elapsed; ledger['totals']['science_seconds']+=elapsed
    assert ledger['totals']['science_seconds']<=p['new_science_seconds']; save(OUT/'LEDGER.json',ledger)
    save(DOC/'FINALIZER_DONE.json',dict(state='STOPPED',all_actual_science_driver_helper_workers_exited=True,
        input_count=len(p['inputs']),SHA_mismatches=0,network_requests=0,epoch=time.time()))
    status=ROOT/'stage/docs/RESEARCH_STATUS.md'
    status.write_text(f"2026-11-27 T750真实接管状态冻结探索资格结束：{final['state']}，完整={complete}，辅助信号门={eligible}，sampled safeGOAL={result['sampled_safe_GOAL']}/6；0新Actor/Value/optimizer/RL，非确定性能力/保旧结论。未来仅允许独立新数据的单恢复RL候选具体预检，不能用pilot选样更新，原T749负结果/T698全保留；见weekend_20261127_29/t750/FINDINGS。\n\n"+status.read_text())


if __name__=='__main__':
    try: main()
    except BaseException:
        save(DOC/'FINALIZER_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True)); raise
