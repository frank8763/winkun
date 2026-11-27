"""Offline matched full18 report with explicit four-case reuse per frozen arm."""
from pathlib import Path
import importlib.util, json, gzip, hashlib, time, os, subprocess, traceback
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
OUT=ROOT/'stage/runs/t752_recovery_retention18';DOC=ROOT/'stage/docs/weekend_20261127_29/t752'


def read(p):return json.loads(Path(p).read_text())
def save(p,v):
    t=Path(str(p)+'.writing');t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def rows(folder):return [json.loads(x) for x in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines()]
def safe(r):return bool(r['complete'] and r['success'] and not r['collision'] and ('fullfield_start_pose' not in r['request']['job'] or not r.get('field_boundary',False)))


def main():
    p=read(OUT/'protocol.json');save(DOC/'FINALIZER_STARTED.json',dict(pid=os.getpid(),epoch=time.time(),network_required=False))
    while True:
        s=subprocess.check_output(['systemctl','--user','show','stage-t752.service','-p','MainPID','-p','ActiveState'],text=True)
        if 'MainPID=0' in s and ('ActiveState=inactive' in s or 'ActiveState=failed' in s):break
        if time.time()>p['absolute_all_stop']-35:
            subprocess.run(['systemctl','--user','stop','stage-t752.service'],check=True,timeout=15);break
        time.sleep(3)
    started=time.time();spec=importlib.util.spec_from_file_location('t752_final_guard',HERE/'run.py')
    C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C);C.stopped();p=C.root_plan();C.verify(p,force=True)
    final=read(OUT/'FINAL_REPORT.json');complete=final['state']=='COMPLETE'
    baseline=p['baseline18_rows'];assert len(baseline)==18
    old={r['job_id'] for r in baseline if safe(r)};assert len(old)==14
    arms={};per_id=[];success={}
    for arm in ['parent','candidate']:
        folder=OUT/(arm+'14');ok=(folder/'summary.json').exists() and (folder/'audit.json').exists() and read(folder/'audit.json')['state']=='PASS'
        complete=complete and ok
        if not ok:
            arms[arm]=dict(state='MISSING_OR_FAILED',full18='MISSING',source4_verified_safe=sum(safe(r) for r in p['source4'][arm]));continue
        summary=read(folder/'summary.json');assert summary['state']=='COMPLETE' and summary['model']==p['models'][arm]
        new=[r for r in rows(folder) if not r.get('exact')];reused=p['source4'][arm]
        assert len(new)==14 and len(reused)==4
        assert not {r['job_id'] for r in new} & {r['job_id'] for r in reused}
        full=new+reused;assert {r['job_id'] for r in full}==set(p['full18_ids'])
        assert all(r['policy_hash']==p['models'][arm]['policy_hash'] and r['loaded_model_sha256']==p['models'][arm]['sha256'] for r in full)
        success[arm]={r['job_id'] for r in full if safe(r)}
        per=[]
        for r in full:
            v=dict(id=r['job_id'],safe=safe(r),collision=r['collision'],timeout=r['timeout'],boundary=r.get('field_boundary',False),
                split='prior_training12' if r['job_id'] in p['prior_training12_ids'] else 'prior_development6',
                prior_normal_safe=r['job_id'] in old,reused_prior4=r in reused,path=r['path'],sha256=r['sha256'])
            per.append(v)
        arms[arm]=dict(state='VERIFIED',safe=len(success[arm]),total=18,
            newly_evaluated_safe=sum(safe(r) for r in new),newly_evaluated_total=14,
            reused_safe=sum(safe(r) for r in reused),reused_total=4,
            collisions=sum(r['collision'] for r in full),timeouts=sum(r['timeout'] for r in full),boundary=sum(r.get('field_boundary',False) for r in full),
            train12_safe=sum(safe(r) and r['job_id'] in p['prior_training12_ids'] for r in full),
            development6_safe=sum(safe(r) and r['job_id'] in p['prior_development6_ids'] for r in full),
            gained_vs_normal=sorted(success[arm]-old),lost_vs_normal=sorted(old-success[arm]),
            model=p['models'][arm],per_id=per)
    paired=None;qualified=None
    if complete:
        paired=dict(candidate_gained_vs_matched_parent=sorted(success['candidate']-success['parent']),
            candidate_lost_vs_matched_parent=sorted(success['parent']-success['candidate']),
            candidate_net_vs_normal=len(success['candidate'])-14,
            candidate_net_vs_matched_parent=len(success['candidate'])-len(success['parent']))
        candidate=arms['candidate'];qualified=(candidate['safe']>=15 and not candidate['lost_vs_normal'] and candidate['collisions']==0)
    result=dict(state=final['state'],complete=complete,baseline_normal=dict(safe=14,total=18),arms=arms,paired=paired,
        full18_deployment_qualified=qualified,scope='18 previously exposed starts, same fixed final budget checkpoint; no independent map claim',
        old403='NOT_EVALUATED',new174='NOT_EVALUATED',layout72='NOT_EVALUATED',other24='NOT_EVALUATED',
        new_Actor=0,new_Value=0,new_optimizer=0,new_RL=0,fixed_total_capacity=False,deployment_tensor_bytes_without_dedup=5563220,
        retained='T698',promotion=False,remote='DEFERRED',epoch=time.time())
    save(DOC/'PAIRED_RESULTS.json',result)
    lines=['# T752: matched frozen recovery systems on the complete exposed18','',
        f"Complete={complete}; full18 deployment gate={qualified}.",'',
        '| system | safe/18 | prior train12 | prior development6 | collisions | retained original14 |',
        '|---|---:|---:|---:|---:|---:|','| original normal T743 | 14 | 9 | 5 | 0 | 14 |']
    for arm,label in [('parent','committed unlearned recovery'),('candidate','same committed system + T751 learned head')]:
        v=arms[arm]
        if v['state']=='VERIFIED':lines.append(f"| {label} | {v['safe']} | {v['train12_safe']} | {v['development6_safe']} | {v['collisions']} | {14-len(v['lost_vs_normal'])} |")
        else:lines.append(f'| {label} | MISSING | MISSING | MISSING | MISSING | MISSING |')
    lines+=['',f'Matched paired differences: {paired}.','',
        'Both arms each evaluated exactly the previously unexecuted14. Each full18 uses its own SAME-policy four prior complete native/exact/audit cases; original normal14 was never added as candidate successes. The two genuine T751 target gains remain verified, but joint retention depends on this complete18 result. Frozen normal parameters do not protect hybrid behavior. No new learning, threshold/teacher/seed selection, best-checkpoint choice or extra task selection occurred here. All18 were already exposed historically; prior development6 is not an unseen-map test. Old403/new174/layout72/other24 remain NOT_EVALUATED. Models/raw/failures/T698 are retained; remote source/backup remain DEFERRED.']
    (DOC/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
    save(DOC/'RESTORE_INDEX.json',dict(state='LOCAL_FRESH_CANONICAL_COMPACT_EXACT_AND_RECEIPTS_SHA',remote='DEFERRED',originals_deleted=0,network_requests=0,
        members=[dict(path=str(f),bytes=f.stat().st_size,sha256=sha(f)) for f in OUT.rglob('*') if f.is_file() and (f.suffix=='.npz' or f.name=='exact_receipts.jsonl')]))
    elapsed=time.time()-started;assert elapsed<120
    ledger=read(OUT/'LEDGER.json');ledger['final_analysis_seconds']=elapsed;ledger['totals']['science_seconds']+=elapsed
    assert ledger['totals']['science_seconds']<=p['new_science_seconds'];save(OUT/'LEDGER.json',ledger)
    save(DOC/'FINALIZER_DONE.json',dict(state='STOPPED',all_actual_science_driver_helper_workers_exited=True,input_count=len(p['inputs']),SHA_mismatches=0,network_requests=0,epoch=time.time()))
    status=ROOT/'stage/docs/RESEARCH_STATUS.md'
    status.write_text(f"2026-11-27 T752完整已曝光18匹配验收结束：{final['state']}，完整={complete}，normal14/18、parent={arms['parent'].get('safe','MISSING')}/18、learned={arms['candidate'].get('safe','MISSING')}/18，完整部署门={qualified}。每臂仅新测14，四项分别按相同policy原完整audit复用；不拼normal成功。old403/174/72/24未测，0新学习，T751两新恢复能力与本轮所有得失分开报告；见weekend_20261127_29/t752/FINDINGS，原件和T698保留。\n\n"+status.read_text())


if __name__=='__main__':
    try:main()
    except BaseException:
        save(DOC/'FINALIZER_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
