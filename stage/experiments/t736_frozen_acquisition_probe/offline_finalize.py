"""Analyze only after actual scientific exit; no optimizer or next launch."""
from pathlib import Path
import datetime,gzip,hashlib,json,os,subprocess,time,traceback
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'stage/runs/t736_frozen_acquisition_probe';DOC=ROOT/'stage/docs/day_20261126/t736';UNIT='stage-t736.service'
def read(p):return json.loads(Path(p).read_text())
def save(p,x):
    temp=Path(str(p)+'.writing');temp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');temp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def main():
    p=read(OUT/'protocol.json');deadline=p['absolute_all_stop']
    save(DOC/'FINALIZER_STARTED.json',dict(pid=os.getpid(),epoch=time.time(),network_required=False))
    while True:
        state=subprocess.check_output(['systemctl','--user','show',UNIT,'-p','MainPID','-p','ActiveState'],text=True)
        if 'MainPID=0' in state and ('ActiveState=inactive' in state or 'ActiveState=failed' in state):break
        if time.time()>deadline-30:
            subprocess.run(['systemctl','--user','stop',UNIT],check=True,timeout=15);break
        time.sleep(3)
    started=time.time();final=read(OUT/'FINAL_REPORT.json');driver=read(OUT/'DRIVER_STARTED.json')
    assert final['all_scientific_processes_stopped'] and final['helper_stopped']
    assert all(not Path('/proc',str(pid)).exists() for pid in final['scientific_pids']+[driver['pid']])
    ref=p['_input_manifest'];assert sha(ref['path'])==ref['sha256'];inputs=read(ref['path'])
    assert all(sha(f)==h for f,h,*_ in inputs)
    if '_study_data' in p:
        ref=p['_study_data'];assert sha(ref['path'])==ref['sha256'];p.update(read(ref['path']))
    import numpy as np
    panels={};all_rows={}
    for arm in ['bc','first_rl','third_rl']:
        folder=OUT/arm;sm=read(folder/'summary.json') if (folder/'summary.json').exists() else {}
        audit=read(folder/'audit.json') if (folder/'audit.json').exists() else {}
        valid=sm.get('state')=='COMPLETE' and audit.get('state')=='PASS'
        rows=[json.loads(x) for x in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines()] if (folder/'cases.jsonl.gz').exists() else []
        all_rows[arm]={r['job_id']:r for r in rows if not r.get('exact')}
        per=[]
        if valid:
            for j in p['panels'][arm]['jobs']:
                row=all_rows[arm][j['id']]
                with np.load(row['path'],allow_pickle=False) as a:
                    xy=np.vstack([a['poses'][:,:2],a['next_poses'][-1:,:2]])
                    dist=np.linalg.norm(xy-a['task_goal_xy'],axis=1)
                    per.append(dict(id=j['id'],safe=j['id'] in sm['success_ids'],collision=row['collision'],
                        timeout=not row['success'] and not row['collision'],boundary=bool(row.get('field_boundary')),
                        closest_m=float(dist.min()),final_m=float(dist[-1]),native_steps=int(a['native_counts'].sum()),
                        first_action=a['actions'][0].tolist(),mean_location_abs=np.abs(a['locations']).mean(0).tolist(),
                        saturation_fraction=(np.abs(a['locations'])>=.95).mean(0).tolist()))
        panels[arm]=dict(verified=valid,state=sm.get('state','MISSING'),audit=audit.get('state','MISSING'),
            model=p['models'][arm],total=12,safe=sm.get('success') if valid else None,
            success_ids=sm.get('success_ids') if valid else None,collision_ids=sm.get('collision_ids') if valid else None,
            timeout_ids=sm.get('timeout_ids') if valid else None,boundary_ids=sm.get('boundary_ids') if valid else None,
            per_id=per,mean_final_m=float(np.mean([r['final_m'] for r in per])) if valid else None,
            mean_closest_m=float(np.mean([r['closest_m'] for r in per])) if valid else None)
    paired={};bc=panels['bc'];base=set(bc['success_ids'] or [])
    for arm in ['first_rl','third_rl']:
        row=panels[arm];valid=bc['verified'] and row['verified'];ss=set(row['success_ids'] or []);per=[]
        if valid:
            for key in p['training_ids']:
                r=all_rows['bc'][key];s=all_rows[arm][key]
                with np.load(r['path'],allow_pickle=False) as a,np.load(s['path'],allow_pickle=False) as b:
                    # Compare only shared cumulative native time points; no
                    # interpolation across unmatched integration times.
                    ta=np.r_[0,np.cumsum(a['native_counts'])[:-1]];tb=np.r_[0,np.cumsum(b['native_counts'])[:-1]]
                    times,ia,ib=np.intersect1d(ta,tb,return_indices=True)
                    separation=np.linalg.norm(a['poses'][ia,:2]-b['poses'][ib,:2],axis=1)
                    index=np.flatnonzero(separation>=.01)
                    per.append(dict(id=key,first_action_max_abs_difference=float(np.abs(a['actions'][0]-b['actions'][0]).max()),
                        shared_native_time_count=len(times),first_1cm_native_step=int(times[index[0]]) if len(index) else None))
        paired[arm]=dict(verified=valid,gained_vs_BC=sorted(ss-base) if valid else None,
            lost_vs_BC=sorted(base-ss) if valid else None,per_id=per)
    complete=final['state']=='COMPLETE' and all(v['verified'] for v in panels.values())
    baseline=p['panels']['bc']['baseline_rows']
    b0safe=sorted(r['job_id'] for r in baseline if r['success'] and not r['collision'] and not r.get('field_boundary',False))
    result=dict(state=final['state'],complete_all_panels=complete,panels=panels,paired=paired,
        B0_reused_same_id_success_ids=b0safe,B0_same12_safe=len(b0safe),training_ids=p['training_ids'],
        new_optimizer=0,new_gradients=0,new_RL=False,new_models=0,old_T735_training_audit='MISSING_NOT_REPAIRED',
        original_T735_state='FAILED_UNCHANGED',scope='fixed exposed12 original training starts only',
        no_old403_forgetting_or_new174_claim=True,no_component_causal_identification=True,
        checkpoint_behavior_audit_distinct_from_training_provenance_audit=True,
        cost=read(OUT/'LEDGER.json'),retained='T698',no_next_science=True,epoch=time.time())
    save(DOC/'PAIRED_RESULTS.json',result)
    lines=['# T736 frozen deterministic checkpoint comparison','',
        f"State {final['state']}; complete {complete}. Zero training/gradients/optimizer; B0 same12 reused safe {len(b0safe)}.",'',
        '| checkpoint | verified | safe/12 | collision | timeout | BC gains | BC losses |',
        '|---|---|---:|---:|---:|---:|---:|']
    for arm,v in panels.items():
        contrast=paired.get(arm,{})
        lines.append(f"| {arm} | {v['verified']} | {v['safe']} | {len(v['collision_ids']) if v['verified'] else 'MISSING'} | {len(v['timeout_ids']) if v['verified'] else 'MISSING'} | {len(contrast.get('gained_vs_BC') or []) if contrast.get('verified') else '-'} | {len(contrast.get('lost_vs_BC') or []) if contrast.get('verified') else '-'} |")
    lines+=['','T735 original FAILED and independent training audit MISSING remain unchanged. This new audit certifies frozen checkpoint behavior only. Fixed same-start deterministic changes locate the total checkpoint update effect; they do not isolate Adam/GRU/Value/reward mechanisms or prove unseen-map generalization/old403 retention. Original12 are exposed training starts; exact repeats are not independent seeds. T698 and all original models/raw/errors retained; no promotion or automatic next science.']
    (DOC/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
    elapsed=time.time()-started;assert elapsed<180
    ledger=read(ROOT/'stage/docs/weekend_20261120_23/LEDGER.json')
    entry=next(x for x in ledger['new_thursday_experiments'] if x['id']=='T736')
    assert 'final_analysis_seconds' not in entry;entry['final_analysis_seconds']=elapsed
    ledger['science_seconds']+=elapsed;assert ledger['science_seconds']<=180000
    save(ROOT/'stage/docs/weekend_20261120_23/LEDGER.json',ledger)
    status=ROOT/'stage/docs/RESEARCH_STATUS.md';status.write_text(f"2026-11-26 T736固定模型同12起点零学习诊断结束：{final['state']}，完整={complete}；BC/firstRL/thirdRL safe="+str([panels[k]['safe'] for k in ['bc','first_rl','third_rl']])+"，见day_20261126/t736/PAIRED_RESULTS。原T735FAILED/训练audit缺测不改，不作旧403/174泛化或具体梯度因果结论。T698保留，无下一自动科学任务。\n\n"+status.read_text())
    save(DOC/'DEFERRED_TRANSPORT.json',dict(new_remote_requests=0,charged_transport_seconds=0,state='OFFLINE_DEFERRED',originals_deleted=0))
    save(DOC/'FINALIZER_DONE.json',dict(state='STOPPED',actual_science_driver_helper_workers_exit=True,
        input_count=len(inputs),SHA_mismatches=0,network_required=False,no_next_science=True,epoch=time.time()))

if __name__=='__main__':
    try:main()
    except BaseException:
        save(DOC/'FINALIZER_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
