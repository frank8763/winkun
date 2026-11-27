"""One-shot metadata-only finalizer; no external heartbeat or network."""
from pathlib import Path
import json,gzip,hashlib,time,subprocess,os,traceback,importlib.util
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
OUT=ROOT/'stage/runs/t743_coupled_support';DOC=ROOT/'stage/docs/day_20261127/t743'
def read(p):return json.loads(Path(p).read_text())
def save(p,d):
    t=Path(str(p)+'.writing');t.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def safe(r):return bool(r['success'] and not r['collision'] and not r.get('field_boundary'))
def cases(name):
    folder=OUT/name
    if not (folder/'summary.json').exists() or not (folder/'audit.json').exists():return None
    s=read(folder/'summary.json');a=read(folder/'audit.json')
    if s['state']!='COMPLETE' or a['state']!='PASS':return None
    rr=[json.loads(x) for x in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines()]
    return [r for r in rr if not r.get('exact')]
def metric(rows,ids=None):
    if rows is None:return dict(status='MISSING',safe=None)
    if ids is not None:rows=[r for r in rows if r['job_id'] in ids]
    assert len({r['job_id'] for r in rows})==len(rows)
    return dict(status='VERIFIED',safe=sum(safe(r) for r in rows),total=len(rows),success_ids=sorted(r['job_id'] for r in rows if safe(r)),
        collision_ids=sorted(r['job_id'] for r in rows if r['collision']),timeout_ids=sorted(r['job_id'] for r in rows if not r['success'] and not r['collision']),boundary_ids=sorted(r['job_id'] for r in rows if r.get('field_boundary')))

def main():
    p=read(OUT/'protocol.json');save(DOC/'FINALIZER_STARTED.json',dict(pid=os.getpid(),epoch=time.time(),network_required=False))
    while True:
        st=subprocess.check_output(['systemctl','--user','show','stage-t743.service','-p','MainPID','-p','ActiveState'],text=True)
        if 'MainPID=0' in st and ('ActiveState=inactive' in st or 'ActiveState=failed' in st):break
        if time.time()>p['absolute_all_stop']-30:
            subprocess.run(['systemctl','--user','stop','stage-t743.service'],check=True,timeout=15);break
        time.sleep(3)
    started=time.time()
    spec=importlib.util.spec_from_file_location('t743_final_guard',HERE/'run.py');C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)
    C.stopped();p=C.root_plan();C.verify(p,force=True)
    final=read(OUT/'FINAL_REPORT.json');e=read(DOC/'REFERENCE_EVIDENCE.json');old=set(p['required403_ids']);sources=set(p['source_ids'])
    known=e['compact_known'];rk=e['replay_known']
    def historic_old(s):
        ss=set(s['success_ids'])&old
        return dict(status='VERIFIED_HISTORICAL',safe=len(ss),total=len(old),success_ids=sorted(ss))
    replay_new=cases('replay50_missing96')
    if replay_new is not None:replay_new=e['replay78_rows']+replay_new
    candidate_old=cases('candidate_old410');candidate_new=cases('candidate_new174')
    arms={
        'compact':dict(old403=historic_old(known),source7=dict(safe=len(set(known['success_ids'])&sources),total=7),exposed174=metric(e['compact174_rows']),prospective24=metric(cases('compact_other24'))),
        'replay50':dict(old403=historic_old(rk),source7=dict(safe=len(set(rk['success_ids'])&sources),total=7),exposed174=metric(replay_new),prospective24=metric(cases('replay50_other24'))),
        'candidate':dict(old403=metric(candidate_old,old),source7=metric(candidate_old,sources),exposed174=metric(candidate_new),prospective24=metric(cases('candidate_other24')))}
    complete=final['state']=='COMPLETE' and all(all(a[k]['safe'] is not None for k in ['old403','exposed174','prospective24']) for a in arms.values())
    paired={}
    if complete:
        for key in ['old403','exposed174','prospective24']:
            aa=set(arms['compact'][key]['success_ids']);bb=set(arms['candidate'][key]['success_ids'])
            paired[key]=dict(gained=sorted(bb-aa),lost=sorted(aa-bb),net=len(bb)-len(aa))
    # Complete old history is required; no missing panel silently becomes zero.
    positive=complete and arms['candidate']['old403']['safe']==403 and arms['candidate']['source7']['safe']==7 and arms['candidate']['exposed174']['safe']>77 and len(arms['candidate']['exposed174']['collision_ids'])<=53
    result=dict(state=final['state'],complete_all_panels=complete,arms=arms,paired_vs_compact=paired,primary_mechanism_positive=positive if complete else None,
        scope='One fixed exposed-panel mechanism ablation; no new-map or multi-seed claim',retained='T698',model_promotion=False,new_RL=False,
        remote='DEFERRED',old_failures_preserved=True,cost=read(OUT/'LEDGER.json'),epoch=time.time())
    save(DOC/'PAIRED_RESULTS.json',result)
    lines=['# T743 fixed-capacity coupled-support comparison','',f"Scientific state {final['state']}; complete panels {complete}; primary mechanism marker {result['primary_mechanism_positive']}.",'',
        '| model | old403 safe | source7 safe | new174 safe | new collisions | other24 safe |',
        '|---|---:|---:|---:|---:|---:|']
    for name,a in arms.items():
        n=a['exposed174'];lines.append(f"| {name} | {a['old403']['safe']} | {a['source7']['safe']} | {n['safe']} | {len(n['collision_ids']) if 'collision_ids' in n else 'MISSING'} | {a['prospective24']['safe']} |")
    lines+=['','The primary comparison changes support isolation and jointly fits source coefficients at identical parent, projection, centers, source information and 157684 added tensor bytes. Replay50 uses the same parent and the slightly larger 161584-byte added MLP budget, a historical replay objective and historical optimization cost; it is a strong reference, not an identical-objective/compute causal control. Existing audited outcomes are reused only for the identical policy and fixed IDs/initial contracts. Missing is not failed. One exposed development comparison is not a novel algorithm, statistical superiority, solved forgetting, or unseen-map generalization. No automatic next experiment or model promotion. Originals remain; source/backup remote DEFERRED.']
    (DOC/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
    index=[dict(path=str(f),bytes=f.stat().st_size,sha256=sha(f)) for f in OUT.rglob('*') if f.is_file() and (f.suffix=='.npz' or f.name.endswith('.pt.gz'))]
    save(DOC/'RESTORE_INDEX.json',dict(state='LOCAL_ORIGINALS_SHA_VERIFIED_REMOTE_DEFERRED',members=index,originals_deleted=0,network_requests=0))
    elapsed=time.time()-started;assert elapsed<180
    ledger=read(OUT/'LEDGER.json');ledger['final_analysis_seconds']=elapsed;ledger['totals']['science_seconds']+=elapsed;assert ledger['totals']['science_seconds']<=p['new_science_seconds'];save(OUT/'LEDGER.json',ledger)
    status=ROOT/'stage/docs/RESEARCH_STATUS.md'
    status.write_text(f"2026-11-27 T743结束：{final['state']}，完整={complete}、局部支持机制标记={result['primary_mechanism_positive']}；candidate旧{arms['candidate']['old403']['safe']}/403、新{arms['candidate']['exposed174']['safe']}/174。全部科学/driver/helper/unit真退，输入SHA复核无变化，原失败/raw与T698保留。见day_20261127/t743/FINDINGS；无晋升/无自动下一科学，remoteDEFERRED。\n\n"+status.read_text())
    save(DOC/'FINALIZER_DONE.json',dict(state='STOPPED',all_actual_science_driver_helper_workers_exited=True,locked_inputs=len(p['inputs']),SHA_mismatches=0,raw_model_members=len(index),elapsed_seconds=elapsed,network_requests=0,epoch=time.time()))

if __name__=='__main__':
    try:main()
    except BaseException:save(DOC/'FINALIZER_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
