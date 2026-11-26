"""Offline one-shot finalizer; verifies true exits and complete paired panels."""
from pathlib import Path
import hashlib,json,os,subprocess,time,gzip,traceback,datetime
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'stage/runs/t741_stochastic_recovery';DOC=ROOT/'stage/docs/overnight_20261126_27/t741';UNIT='stage-t741.service'
def read(p):return json.loads(Path(p).read_text())
def save(p,x):
    tmp=Path(str(p)+'.writing');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def rows(folder):return [json.loads(x) for x in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines()]
def panel(p,arm,key):
    folder=OUT/(arm+'_'+key)
    if not (folder/'summary.json').exists() or not (folder/'audit.json').exists():return dict(state='MISSING',verified=False)
    s=read(folder/'summary.json');a=read(folder/'audit.json')
    if s['state']!='COMPLETE' or a['state']!='PASS':return dict(state='FAILED_OR_PROVISIONAL',verified=False,summary=s,audit=a)
    result=dict(state='VERIFIED',verified=True,safe=s['success'],total=s['total'],success_ids=s['success_ids'],collision_ids=s['collision_ids'],timeout_ids=s['timeout_ids'],boundary_ids=s['boundary_ids'],model=s['model'])
    ss=set(s['success_ids']);base={r['job_id']:r for r in p['panels'][key].get('baseline_rows',[])}
    safe=lambda r:bool(r['success'] and not r['collision'] and not r.get('field_boundary'))
    bs={k for k,v in base.items() if safe(v)}
    if base:result.update(baseline_safe=len(bs),gained_vs_baseline=sorted(ss-bs),lost_vs_baseline=sorted(bs-ss))
    if key=='exposed174':
        for split,ids in [('training12',p['training_ids']),('development6',p['validation_ids'])]:result[split]=dict(safe=len(ss&set(ids)),total=len(ids),success_ids=sorted(ss&set(ids)))
    return result

def main():
    p=read(OUT/'protocol.json');save(DOC/'FINALIZER_STARTED.json',dict(pid=os.getpid(),epoch=time.time(),network_required=False))
    while True:
        st=subprocess.check_output(['systemctl','--user','show',UNIT,'-p','MainPID','-p','ActiveState'],text=True)
        if 'MainPID=0' in st and ('ActiveState=inactive' in st or 'ActiveState=failed' in st):break
        if time.time()>p['absolute_all_stop']-30:
            subprocess.run(['systemctl','--user','stop',UNIT],check=True,timeout=15);break
        time.sleep(3)
    started=time.time();final=read(OUT/'FINAL_REPORT.json');driver=read(OUT/'DRIVER_STARTED.json')
    assert final['all_scientific_processes_stopped'] and final['helper_stopped']
    assert not any(Path('/proc',str(pid)).exists() for pid in final['scientific_pids']+[driver['pid']])
    ref=p['_input_manifest'];assert sha(ref['path'])==ref['sha256'];inputs=read(ref['path']);assert all(sha(f)==h for f,h,*_ in inputs)
    if '_study_data' in p:ref=p['_study_data'];assert sha(ref['path'])==ref['sha256'];p.update(read(ref['path']))
    stop=read(OUT/'STOP_DECISION.json') if (OUT/'STOP_DECISION.json').exists() else None
    gate=read(OUT/'recovery/gate.json') if (OUT/'recovery/gate.json').exists() else None
    rr=rows(OUT/'recovery') if (OUT/'recovery/cases.jsonl.gz').exists() else []
    recovery_results=[dict(id=r['job_id'],safe=bool(r['success'] and not r['collision'] and not r.get('field_boundary')),collision=r['collision'],timeout=bool(not r['success'] and not r['collision']),boundary=bool(r.get('field_boundary')),teacher=r['request']['model'],seed=r['seed'],path=r['path'],sha256=r['sha256']) for r in rr if not r.get('exact')]
    result=dict(state=final['state'],scope_stop=stop,recovery_gate=gate,recovery_results=recovery_results,arms={},new_RL=False,exposed_tasks_not_unseen_maps=True,original_T735_training_audit='MISSING_UNCHANGED',no_automatic_promotion=True,retained='T698',epoch=time.time())
    for arm in ['nominal_control','qualified_augmentation']:
        result['arms'][arm]={key:panel(p,arm,key) for key in ['old403','exposed174','prospective24']}
        ta=OUT/arm/'audit.json';result['arms'][arm]['training_audit']=read(ta)['state'] if ta.exists() else 'MISSING'
    complete=final['state']=='COMPLETE' and all(v['training_audit']=='PASS' and all(v[k]['verified'] for k in ['old403','exposed174','prospective24']) for v in result['arms'].values());result['complete_all_panels']=complete
    comparisons={}
    if complete:
        A=result['arms']['nominal_control'];B=result['arms']['qualified_augmentation']
        for k in ['old403','exposed174','prospective24']:
            aa=set(A[k]['success_ids']);bb=set(B[k]['success_ids']);comparisons[k]=dict(gained_B_vs_A=sorted(bb-aa),lost_B_vs_A=sorted(aa-bb),safe_difference=len(bb)-len(aa),collision_difference=len(B[k]['collision_ids'])-len(A[k]['collision_ids']))
        new=B['exposed174'];result['new_capability_marker']=new['training12']['safe']>=9 and new['development6']['safe']>=3 and new['safe']>=102 and len(new['collision_ids'])<=41
        result['joint_practical_marker']=result['new_capability_marker'] and len(B['old403']['lost_vs_baseline'])<=4
    else:result['new_capability_marker']=None;result['joint_practical_marker']=None
    result['stochastic_failed4_recovery_counts']={jid:sum(x['safe'] for x in recovery_results if x['id']==jid) for jid in p['recovery_seeds']}
    result['existing_T740_recovery_reused']=True
    result['paired_comparisons']=comparisons;result['cost']=read(OUT/'LEDGER.json');save(DOC/'PAIRED_RESULTS.json',result)
    text=['# T741 fixed qualified-recovery-data comparison','',f"State {final['state']}; complete all training/native panels {complete}; scope stop {stop}.",'',f"Recovery-qualified IDs: {gate.get('qualified_ids') if gate else 'MISSING'}.",f"Stochastic recoveries per BC-failed ID (4 fixed samples each): {result['stochastic_failed4_recovery_counts']}.",'','| final arm | old403 safe | new174 safe | other24 safe | training12 | dev6 |','|---|---:|---:|---:|---:|---:|']
    for arm,v in result['arms'].items():
        n=v['exposed174'];text.append('| '+arm+' | '+' | '.join(str(v[k].get('safe','MISSING')) for k in ['old403','exposed174','prospective24'])+' | '+str(n.get('training12',{}).get('safe','MISSING'))+' | '+str(n.get('development6',{}).get('safe','MISSING'))+' |')
    text+=['',f"New capability engineering marker: {result['new_capability_marker']}; joint marker: {result['joint_practical_marker']}.",'','One fixed stochastic recovery acquisition and matched 96-step data intervention, one training seed on exposed tasks. Nominal and augmented fits run concurrently on separate Stage cores. A four-failure stochastic negative does not skip the already-registered nominal-versus-existing-qualified-data test. A qualified teacher suffix is not a single student skill. DAgger-style augmentation is established work, including prior Stage recovery studies; no new algorithm, generalization, statistical superiority or solved forgetting claim is made. All raw/model/failure originals and T698 remain. Remote backup/source DEFERRED; no network requests. No automatic next experiment.']
    (DOC/'FINDINGS.md').write_text('\n'.join(text)+'\n')
    # Bounded complete local payload index, without recursively hashing receipts.
    files=[f for f in OUT.rglob('*') if f.is_file() and (f.suffix=='.npz' or f.name.endswith('.pt.gz'))]
    index=[dict(path=str(f),bytes=f.stat().st_size,sha256=sha(f)) for f in files]
    save(DOC/'RESTORE_INDEX.json',dict(state='LOCAL_ORIGINALS_SHA_VERIFIED_REMOTE_DEFERRED',members=index,bytes=sum(x['bytes'] for x in index),originals_deleted=0,network_requests=0))
    led=read(OUT/'LEDGER.json');elapsed=time.time()-started;assert elapsed<180;led['final_analysis_seconds']=elapsed;led['totals']['science_seconds']+=elapsed;assert led['totals']['science_seconds']<=p['new_science_seconds']
    old=read(ROOT/'stage/runs/t740_recovery_aggregation/LEDGER.json')['totals'];assert old['science_seconds']+led['totals']['science_seconds']<=p['combined_T740_T741_caps']['science'];save(OUT/'LEDGER.json',led)
    date=datetime.datetime.fromtimestamp(time.time(),datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d')
    status=ROOT/'stage/docs/RESEARCH_STATUS.md';status.write_text(f"{date} T741固定两臂纠正数据对照结束：{final['state']}，完整={complete}；scope_stop={stop}，新能力标记{result['new_capability_marker']}、共同权衡标记{result['joint_practical_marker']}。全部source输入SHA0变化/science-driver-helper-workers真退，单seed已曝光面板非泛化或新算法；见overnight_20261126_27/t741/PAIRED_RESULTS。T698及全部旧失败/raw保留，remoteDEFERRED，无自动下一任务。\n\n"+status.read_text())
    save(DOC/'DEFERRED_TRANSPORT.json',dict(state='OFFLINE_DEFERRED',new_remote_requests=0,charged_transport_seconds=0,originals_deleted=0))
    save(DOC/'FINALIZER_DONE.json',dict(state='STOPPED',actual_science_driver_helper_workers_exit=True,input_count=len(inputs),SHA_mismatches=0,raw_and_model_members=len(index),network_required=False,no_next_science=True,epoch=time.time()))
if __name__=='__main__':
    try:main()
    except BaseException:save(DOC/'FINALIZER_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
