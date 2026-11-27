"""One-shot complete fixed-projection comparison; no next experiment."""
from pathlib import Path
import json,gzip,hashlib,subprocess,time,os,traceback,importlib.util
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
OUT=ROOT/'stage/runs/t746_behavior_signature_projection';DOC=ROOT/'stage/docs/day_20261127/t746'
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
def metric(rows,ids=None):
    if rows is None:return dict(state='MISSING',safe=None)
    if ids is not None:rows=[r for r in rows if r['job_id'] in ids]
    assert len({r['job_id'] for r in rows})==len(rows)
    return dict(state='VERIFIED',total=len(rows),safe=sum(safe(r) for r in rows),success_ids=sorted(r['job_id'] for r in rows if safe(r)),collisions=sum(r['collision'] for r in rows),
        timeouts=sum(not r['success'] and not r['collision'] for r in rows),applicable_boundaries=sum('fullfield_start_pose' in r['request']['job'] and r.get('field_boundary',False) for r in rows))
def cases(name):
    folder=OUT/name
    if not (folder/'summary.json').exists() or not (folder/'audit.json').exists():return None
    s=read(folder/'summary.json');a=read(folder/'audit.json')
    if s['state']!='COMPLETE' or a['state']!='PASS':return None
    rr=[json.loads(x) for x in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines() if not json.loads(x).get('exact')]
    assert metric(rr)['success_ids']==s['success_ids'];return rr
def main():
    p=read(OUT/'protocol.json');save(DOC/'FINALIZER_STARTED.json',dict(pid=os.getpid(),epoch=time.time(),network_required=False))
    while True:
        st=subprocess.check_output(['systemctl','--user','show','stage-t746.service','-p','MainPID','-p','ActiveState'],text=True)
        if 'MainPID=0' in st and ('ActiveState=inactive' in st or 'ActiveState=failed' in st):break
        if time.time()>p['absolute_all_stop']-30:
            subprocess.run(['systemctl','--user','stop','stage-t746.service'],check=True,timeout=15);break
        time.sleep(3)
    started=time.time();spec=importlib.util.spec_from_file_location('t746_final_guard',HERE/'run.py');C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)
    C.stopped();p=C.root_plan();C.verify(p,force=True);e=read(DOC/'REFERENCE_EVIDENCE.json');final=read(OUT/'FINAL_REPORT.json')
    old=set(p['required403_ids']);source=set(p['source_ids']);arms={};actual={}
    for arm in ['random_projection_T743','behavior_projection_T746']:
        panels={}
        for key in ['old410','exposed174','layout72','prospective24']:
            rr=e['references'][key]['rows'] if arm=='random_projection_T743' else cases('candidate_'+key)
            if arm=='behavior_projection_T746':actual[key]=rr
            if key=='old410':panels['old403']=metric(rr,old);panels['source7']=metric(rr,source)
            else:panels[key]=metric(rr)
        arms[arm]=panels
    complete=final['state']=='COMPLETE' and all(v is not None for v in actual.values()) and read(OUT/'fit/audit.json')['state']=='PASS'
    paired={}
    if complete:
        for key in ['old403','source7','exposed174','layout72','prospective24']:
            aa=set(arms['random_projection_T743'][key]['success_ids']);bb=set(arms['behavior_projection_T746'][key]['success_ids'])
            paired[key]=dict(gained=sorted(bb-aa),lost=sorted(aa-bb),net=len(bb)-len(aa))
    b=arms['behavior_projection_T746'];a=arms['random_projection_T743']
    keep=complete and b['old403']['safe']==403 and b['source7']['safe']==7
    development=keep and b['exposed174']['safe']>a['exposed174']['safe'] and b['exposed174']['collisions']<=a['exposed174']['collisions'] if complete else None
    transfer=keep and b['layout72']['safe']>a['layout72']['safe'] and b['layout72']['collisions']<=a['layout72']['collisions'] if complete else None
    result=dict(state=final['state'],complete_all_panels=complete,arms=arms,paired=paired,full_keep_marker=keep if complete else None,development_marker=development,layout_transfer_marker=transfer,
        no_unseen_map_or_training_seed_claim=True,method_novelty=False,retained='T698',promotion=False,remote='DEFERRED',cost=read(OUT/'LEDGER.json'),epoch=time.time())
    save(DOC/'PAIRED_RESULTS.json',result)
    lines=['# T746 fixed-capacity behavior-signature projection comparison','',f"State {final['state']}; complete panels {complete}; keep {result['full_keep_marker']}; development {development}; layout transfer {transfer}.",'',
        '| model | old403 | source7 | new174 safe | new collisions | layout72 safe | layout collisions | other24 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,v in arms.items():lines.append(f"| {name} | {v['old403']['safe']} | {v['source7']['safe']} | {v['exposed174']['safe']} | {v['exposed174'].get('collisions','MISSING')} | {v['layout72']['safe']} | {v['layout72'].get('collisions','MISSING')} | {v['prospective24']['safe']} |")
    lines+=['','One intervention replaces the fixed random184x8 projection by a fixed ridge fit to temporal executed-correction signatures from original old403/source7 data only. Source signatures at offsets0,1,2,4 are regression labels, not proof that nearby states admit the same safe action. Deployment capacity, parent and1737-center budget remain fixed; old-query zero support and complete old/source owncarry command equality must be verified again. No T743/T744/T745 evaluation labels or states train the projection. These already exposed panels test this predetermined hypothesis and do not establish independent maps, seed replication, or a novel algorithm. All old failures/raw and T698 remain; no automatic next experiment or promotion.']
    (DOC/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
    members=[dict(path=str(f),bytes=f.stat().st_size,sha256=sha(f)) for f in OUT.rglob('*') if f.is_file() and (f.suffix=='.npz' or f.name.endswith('.pt.gz'))]
    save(DOC/'RESTORE_INDEX.json',dict(state='LOCAL_ORIGINALS_SHA_VERIFIED_REMOTE_DEFERRED',members=members,originals_deleted=0,network_requests=0))
    elapsed=time.time()-started;assert elapsed<180
    ledger=read(OUT/'LEDGER.json');ledger['final_analysis_seconds']=elapsed;ledger['totals']['science_seconds']+=elapsed;assert ledger['totals']['science_seconds']<=p['new_science_seconds'];save(OUT/'LEDGER.json',ledger)
    status=ROOT/'stage/docs/RESEARCH_STATUS.md';status.write_text(f"2026-11-27 T746单行为签名投影候选结束：{final['state']}，完整={complete}、旧保护={result['full_keep_marker']}、开发标记={development}、布局迁移标记={transfer}。全部科学/driver/helper/unit真退、输入SHA0变化；见day_20261127/t746/FINDINGS，原失败/raw与T698保留，无自动下一项/无晋升，remoteDEFERRED。\n\n"+status.read_text())
    save(DOC/'FINALIZER_DONE.json',dict(state='STOPPED',all_actual_science_driver_helper_workers_exited=True,input_count=len(p['inputs']),SHA_mismatches=0,raw_model_members=len(members),epoch=time.time(),network_requests=0))
if __name__=='__main__':
    try:main()
    except BaseException:save(DOC/'FINALIZER_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
