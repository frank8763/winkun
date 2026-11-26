"""Standard-library-only offline finalizer; hash files in bounded chunks."""
from pathlib import Path
import datetime,hashlib,json,os,subprocess,time,traceback
ROOT=Path(__file__).resolve().parents[3];DOC=ROOT/'stage/docs/day_20261126/t732';OUT=ROOT/'stage/runs/t732_full_network_td3';UNIT='stage-t732.service'
def read(p):return json.loads(Path(p).read_text())
def save(p,v):
 t=Path(str(p)+'.writing');t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def main():
 a=read(DOC/'AUTHORIZATION.json');save(DOC/'FINALIZER_STARTED.json',dict(pid=os.getpid(),epoch=time.time(),network_required=False))
 while True:
  s=subprocess.check_output(['systemctl','--user','show',UNIT,'-p','MainPID','-p','ActiveState'],text=True)
  if 'MainPID=0' in s and ('ActiveState=inactive' in s or 'ActiveState=failed' in s):break
  if time.time()>a['absolute_all_stop']-30:
   subprocess.run(['systemctl','--user','stop',UNIT],check=True,timeout=15);break
  time.sleep(3)
 started=time.time();report=read(OUT/'FINAL_REPORT.json') if (OUT/'FINAL_REPORT.json').exists() else dict(state='MISSING_FINAL_REPORT')
 if 'scientific_pids' in report:
  assert report['all_scientific_processes_stopped'] and report['helper_stopped']
  assert all(not Path('/proc',str(pid)).exists() for pid in report['scientific_pids']+[read(OUT/'DRIVER_STARTED.json')['pid']])
 p=read(OUT/'protocol.json');m=p['_input_manifest'];assert sha(m['path'])==m['sha256'];inputs=read(m['path']);assert all(sha(f)==h for f,h,*_ in inputs)
 if '_study_data' in p:
  ref=p['_study_data'];assert sha(ref['path'])==ref['sha256'];p.update(read(ref['path']))
 controls=read(ROOT/'stage/docs/day_20261125/t727/PAIRED_RESULTS.json');training=[];panels={}
 for i in range(6):
  folder=OUT/f'train_{i}';au=read(folder/'audit.json') if (folder/'audit.json').exists() else {};sm=read(folder/'summary.json') if (folder/'summary.json').exists() else {}
  training.append(dict(child=f'train_{i}',state=sm.get('state','MISSING'),audit=au.get('state','MISSING'),completed_rounds=len(sm.get('rounds',[]))))
 for name in ['old403','exposed174','prospective24']:
  folder=OUT/('final_'+name);sm=read(folder/'summary.json') if (folder/'summary.json').exists() else {};au=read(folder/'audit.json') if (folder/'audit.json').exists() else {};valid=sm.get('state')=='COMPLETE' and au.get('state')=='PASS'
  ss=set(sm.get('success_ids',[]));control=controls['panels'][name];cs=set(control['success_ids'])
  panels[name]=dict(verified=valid,state=sm.get('state','MISSING'),audit=au.get('state','MISSING'),total=len(p['panels'][name]['jobs']),safe=sm.get('success') if valid else None,success_ids=sorted(ss) if valid else None,collision_ids=sm.get('collision_ids') if valid else None,timeout_ids=sm.get('timeout_ids') if valid else None,boundary_ids=sm.get('boundary_ids') if valid else None,vs_T727=dict(safe=control['safe'],gained=sorted(ss-cs) if valid else None,lost=sorted(cs-ss) if valid else None))
 fresh=panels['exposed174'];ss=set(fresh['success_ids'] or []);subsets={}
 for label,key in [('train12','training_ids'),('validation6','validation_ids')]:subsets[label]=dict(safe=len(ss&set(p[key])) if fresh['verified'] else None,total=len(p[key]),success_ids=sorted(ss&set(p[key])) if fresh['verified'] else None)
 complete=report['state']=='COMPLETE' and all(t['audit']=='PASS' and t['completed_rounds']==4 for t in training) and all(v['verified'] for v in panels.values())
 progress=complete and fresh['safe']>=102 and len(fresh['collision_ids'])<=41
 result=dict(state=report['state'],complete_all_panels=complete,new_capability_marker=progress,training=training,panels=panels,subsets=subsets,from_scratch=True,full_trainable_Actor=32258,full_trainable_twin_Critic=64770,train_GRU=False,no_old_task_loss=True,old403_is_capability_profile_not_forgetting=True,capacity_algorithm_seed_budget_not_matched_to_controls=True,cost=read(OUT/'LEDGER.json') if (OUT/'LEDGER.json').exists() else None,retained='T698',no_promotion=True,remote_source_backup='DEFERRED',epoch=time.time())
 save(DOC/'PAIRED_RESULTS.json',result)
 lines=['# T732 full-network TD3 learnability qualification','',f"State {report['state']}; complete {complete}; new-capability marker {progress}.",'','| panel | verified | safe | total | collisions |','|---|---|---:|---:|---:|']
 for k,v in panels.items():lines.append(f"| {k} | {v['verified']} | {v['safe']} | {v['total']} | {len(v['collision_ids']) if v['verified'] else 'MISSING'} |")
 lines+=['','From-scratch single-seed full MLP TD3. No old capability was initialized, so old403 is not a forgetting score. No frozen neural backbone; no recurrent memory trained. Controls differ in capacity, initialization and algorithm; no matched-factor superiority claim. Exposed same-map panels are not unknown-map generalization. A failed marker does not establish TD3 or full-network RL unlearnability. All originals/models/raw preserved; no automatic next candidate. T698 retained.']
 (DOC/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
 ledger_path=ROOT/'stage/docs/weekend_20261120_23/LEDGER.json';ledger=read(ledger_path);entry=next(x for x in ledger['new_thursday_experiments'] if x['id']=='T732');assert 'final_analysis_seconds' not in entry;entry['final_analysis_seconds']=time.time()-started;ledger['science_seconds']+=entry['final_analysis_seconds'];assert ledger['science_seconds']<=180000;save(ledger_path,ledger)
 save(DOC/'DEFERRED_TRANSPORT.json',dict(new_remote_requests=0,charged_transport_seconds=0,state='OFFLINE_DEFERRED',originals_deleted=0))
 status=ROOT/'stage/docs/RESEARCH_STATUS.md';status.write_text(f"2026-11-26 T732完整网络从零TD3资格结束：{report['state']}，完整={complete}、新能力标记={progress}；见day_20261126/t732/PAIRED_RESULTS及FINDINGS。旧403为从零能力剖面，不称遗忘；T698保留，无自动下一科学任务。\n\n"+status.read_text())
 save(DOC/'FINALIZER_DONE.json',dict(state='STOPPED',all_science_driver_helper_workers_actual_exit=True,inputs_checked=len(inputs),input_sha_mismatches=0,no_next_science=True,epoch=time.time()))
if __name__=='__main__':
 try:main()
 except BaseException:save(DOC/'FINALIZER_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),science_not_restarted=True));raise
