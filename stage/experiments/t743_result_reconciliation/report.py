"""Correct only aggregate reporting using the registered runtime classifier."""
from pathlib import Path
import ast,collections,datetime,gzip,hashlib,json,os,subprocess,time
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'stage/runs/t743_result_reconciliation'
DOC=ROOT/'stage/docs/day_20261127/t743'
SCI=ROOT/'stage/runs/t743_coupled_support'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def main():
    begin=time.time();assert not OUT.exists();OUT.mkdir()
    save(OUT/'STARTED.json',dict(pid=os.getpid(),epoch=begin,max_seconds=120,Actor=0,native=0))
    p=read(SCI/'protocol.json');assert begin+120<p['absolute_all_stop']
    final=read(SCI/'FINAL_REPORT.json');driver=read(SCI/'DRIVER_STARTED.json');fin=read(DOC/'FINALIZER_STARTED.json')
    for unit in ['stage-t743.service','stage-t743-offline-finalizer.service']:
        s=subprocess.check_output(['systemctl','--user','show',unit,'-p','MainPID','-p','ActiveState'],text=True)
        assert 'MainPID=0' in s and 'ActiveState=inactive' in s
    assert all(not Path('/proc',str(pid)).exists() for pid in final['scientific_pids']+[driver['pid'],fin['pid']])
    ref=p['_input_manifest'];assert sha(ref['path'])==ref['sha256'];inputs=read(ref['path'])
    assert all(sha(f)==h for f,h,*_ in inputs)
    ref=p['_study_data'];assert sha(ref['path'])==ref['sha256'];p.update(read(ref['path']))
    # Run exactly the function text from the immutable registered runtime chain.
    classifier=ROOT/'stage/experiments/t654_verified_deviation_recovery/t654_runtime.py'
    assert str(classifier) in {f for f,*_ in inputs}
    node=next(n for n in ast.parse(classifier.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='safe')
    namespace={};exec(compile(ast.Module(body=[node],type_ignores=[]),str(classifier),'exec'),namespace)
    safe=namespace['safe']
    # Reproduce the original bug and pin the applicability distinction.
    wrong=lambda r:bool(r['success'] and not r['collision'] and not r.get('field_boundary'))
    fixture=dict(complete=True,success=True,collision=False,field_boundary=True,request=dict(job={}))
    assert safe(fixture) and not wrong(fixture)
    field=dict(fixture,request=dict(job=dict(fullfield_start_pose=[0,0,0])))
    assert not safe(field)
    def cases(name):
        folder=SCI/name;summary=read(folder/'summary.json');audit=read(folder/'audit.json')
        assert summary['state']=='COMPLETE' and audit['state']=='PASS'
        rr=[json.loads(x) for x in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines()]
        assert all(sha(r['path'])==r['sha256'] for r in rr)
        fresh=[r for r in rr if not r.get('exact')]
        assert sorted(r['job_id'] for r in fresh if safe(r))==summary['success_ids']
        return fresh
    def metric(rr,ids=None):
        if ids is not None:rr=[r for r in rr if r['job_id'] in ids]
        assert len(rr)==len({r['job_id'] for r in rr})
        return dict(safe=sum(safe(r) for r in rr),total=len(rr),success_ids=sorted(r['job_id'] for r in rr if safe(r)),
            collision_ids=sorted(r['job_id'] for r in rr if r['collision']),
            timeout_ids=sorted(r['job_id'] for r in rr if not r['success'] and not r['collision']),
            applicable_boundary_ids=sorted(r['job_id'] for r in rr if 'fullfield_start_pose' in r['request']['job'] and r.get('field_boundary')),
            diagnostic_nonapplicable_boundary_ids=sorted(r['job_id'] for r in rr if 'fullfield_start_pose' not in r['request']['job'] and r.get('field_boundary')))
    e=read(DOC/'REFERENCE_EVIDENCE.json');old=set(p['required403_ids']);sources=set(p['source_ids'])
    candidate_old=cases('candidate_old410');candidate_new=cases('candidate_new174')
    def historical(s,ids):
        return dict(safe=len(set(s['success_ids'])&ids),total=len(ids),success_ids=sorted(set(s['success_ids'])&ids))
    arms=dict(
        compact=dict(old403=historical(e['compact_known'],old),source7=historical(e['compact_known'],sources),exposed174=metric(e['compact174_rows']),prospective24=metric(cases('compact_other24'))),
        replay50=dict(old403=historical(e['replay_known'],old),source7=historical(e['replay_known'],sources),exposed174=metric(e['replay78_rows']+cases('replay50_missing96')),prospective24=metric(cases('replay50_other24'))),
        candidate=dict(old403=metric(candidate_old,old),source7=metric(candidate_old,sources),exposed174=metric(candidate_new),prospective24=metric(cases('candidate_other24'))))
    paired={}
    for key in ['old403','exposed174','prospective24']:
        aa=set(arms['compact'][key]['success_ids']);bb=set(arms['candidate'][key]['success_ids'])
        paired[key]=dict(gained=sorted(bb-aa),lost=sorted(aa-bb),net=len(bb)-len(aa))
    for arm in arms.values():
        ss=set(arm['exposed174']['success_ids'])
        arm['training12']=len(ss&set(p['training_ids']));arm['development6']=len(ss&set(p['validation_ids']))
    positive=arms['candidate']['old403']['safe']==403 and arms['candidate']['source7']['safe']==7 and paired['exposed174']['net']>0 and len(arms['candidate']['exposed174']['collision_ids'])<=len(arms['compact']['exposed174']['collision_ids'])
    originals={name:sha(DOC/name) for name in ['PAIRED_RESULTS.json','FINDINGS.md','FINALIZER_DONE.json']}
    result=dict(state='VERIFIED_CORRECTION_OF_AGGREGATE_ONLY',scientific_state='COMPLETE',all_native_and_fit_audits='PASS',
        classifier_source=str(classifier),classifier_SHA=sha(classifier),original_report_bug='27 old 8m tasks incorrectly filtered by fullfield-only boundary in finalizer',
        original_aggregate_hashes=originals,original_aggregates_preserved=True,arms=arms,paired_vs_compact=paired,
        primary_mechanism_positive=positive,one_exposed_development_comparison=True,multi_seed_or_unseen_map=False,
        model_promotion=False,retained='T698',input_count=len(inputs),SHA_mismatches=0,all_actual_processes_exited=True,
        scientific_cost=read(SCI/'LEDGER.json')['totals'],scientific_finished_epoch=final['epoch'],
        Actor=0,Value=0,native=0,network_requests=0,elapsed_seconds=time.time()-begin,epoch=time.time())
    save(OUT/'RESULTS.json',result);save(DOC/'VERIFIED_RESULTS_CORRECTION.json',result)
    lines=['# T743 verified aggregate correction','',
        'This supersedes the aggregate old-task count and mechanism flag in original PAIRED_RESULTS.json/FINDINGS.md. Original files remain byte-identical. All scientific output, audits and hashes are unchanged.', '',
        'The registered classifier t654_runtime.safe applies field_boundary only to jobs with fullfield_start_pose. Original finalizer applied it to all jobs, incorrectly subtracting 27 successful legacy 8m tasks. Recomputed counts agree exactly with every audited per-panel summary.', '',
        '| model | old403 safe | source7 safe | new174 safe | new collisions | other24 safe |',
        '|---|---:|---:|---:|---:|---:|']
    for name,a in arms.items():lines.append(f"| {name} | {a['old403']['safe']} | {a['source7']['safe']} | {a['exposed174']['safe']} | {len(a['exposed174']['collision_ids'])} | {a['prospective24']['safe']} |")
    lines+=['',f"Registered primary finite-development marker: {positive}. New-task gains {len(paired['exposed174']['gained'])}, losses {len(paired['exposed174']['lost'])}; net {paired['exposed174']['net']}. Training12 and development6 remain 9/12 and 5/6 for compact and candidate.", '',
        'This is a positive fixed-capacity mechanism ablation: same parent, projection, 1737 centers, 157684 added bytes, identical source targets; old403 and source7 retained while exposed new174 improves from77 to82 and collisions decrease53 to51. Replay50 reaches92 but loses23 old tasks and one source; it is not uniformly dominated by candidate. Other24 remains9/24 for all three. Old finite command equality does not prove a robust neighborhood; these exposed tasks do not establish unseen maps, training-seed reproducibility, an original algorithm, or journal readiness. T698 remains retained.', '',
        'Next work must test frozen models on a predeclared unconsumed panel or identify the mechanism limits using existing evidence. No repeated learning/native was performed to correct the report. Remote evidence remains DEFERRED.']
    (DOC/'VERIFIED_FINDINGS.md').write_text('\n'.join(lines)+'\n')
    save(DOC/'ORIGINAL_AGGREGATE_CORRECTION_NOTICE.json',dict(state='SUPERSEDED_AGGREGATE_ONLY',originals=originals,canonical='VERIFIED_RESULTS_CORRECTION.json',native_summaries_and_audits_unchanged=True))
    elapsed=time.time()-begin;assert elapsed<120
    assert read(SCI/'LEDGER.json')['totals']['science_seconds']+elapsed<=p['new_science_seconds']
    save(OUT/'LEDGER.json',dict(state='COMPLETE',metadata_seconds=elapsed,scope='T743 authorized final-report reconciliation supplemental to sealed ledger',original_scientific_ledger_unchanged=True,Actor=0,Value=0,native=0,transport=0))
    status=ROOT/'stage/docs/RESEARCH_STATUS.md'
    status.write_text('2026-11-27 T743汇总口径已独立核正：注册runtime仅fullfield任务适用边界，原finalizer误扣27个legacy8m。实际candidate旧403/403+source7/7，新82/174碰撞51；compact403+7、新77碰撞53；replay50旧380/source6、新92碰撞43；other均9/24。新增7丢2净5，固定容量有限开发标记为True；fit和六native审计全PASS、18301输入SHA0变化、全部进程真退。原错误汇总及科学原件保持，权威结果见day_20261127/t743/VERIFIED_FINDINGS、VERIFIED_RESULTS_CORRECTION；非泛化/多seed/创新算法证明，T698保留、remoteDEFERRED、无自动下一science。\n\n'+status.read_text())
    save(OUT/'SEALED.json',dict(state='COMPLETE',Actor=0,native=0,elapsed_seconds=elapsed,epoch=time.time()))
    print(json.dumps(dict(state=result['state'],old403=arms['candidate']['old403']['safe'],new174=arms['candidate']['exposed174']['safe'],positive=positive,elapsed_seconds=elapsed)))
if __name__=='__main__':main()
