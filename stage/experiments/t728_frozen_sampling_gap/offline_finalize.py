from pathlib import Path
import importlib.util,time,subprocess,json,gzip,traceback
import numpy as np
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t728_finalize_controller',HERE/'run.py');C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
def main():
 p=C.root_plan();D,O=C.DOC,C.OUT;C.save(D/'FINALIZER_STARTED.json',dict(pid=__import__('os').getpid(),epoch=time.time(),local_only=True))
 while True:
  props=subprocess.check_output(['systemctl','--user','show',C.UNIT,'-p','MainPID','-p','ActiveState'],text=True)
  if 'MainPID=0' in props and ('ActiveState=inactive' in props or 'ActiveState=failed' in props):break
  if time.time()>p['absolute_all_stop']-5:subprocess.run(['systemctl','--user','stop',C.UNIT],check=True,timeout=10);break
  time.sleep(3)
 C.stopped();final=C.read(O/'FINAL_REPORT.json');arms={};complete=final['state']=='COMPLETE'
 for name in ['MC','T727']:
  folder=O/name;sm=C.read(folder/'summary.json') if (folder/'summary.json').exists() else {};au=C.read(folder/'audit.json') if (folder/'audit.json').exists() else {};valid=sm.get('state')=='COMPLETE' and au.get('state')=='PASS';complete &=valid
  if not valid:arms[name]=dict(verified=False,sampled_safe=None);continue
  rows=[json.loads(x) for x in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines()];fresh=[r for r in rows if not r.get('exact')];det={r['job_id']:r for r in p['panels'][name]['deterministic_rows']};ids=[j['id'] for j in p['panels'][name]['jobs'][:18]];diff=[];conditions=[]
  for id in ids:
   rr=[r for r in fresh if r['job_id']==id];assert len(rr)==3;safe=lambda r:C.M.N.T.Prior.safe(r);fraction=sum(safe(r) for r in rr)/3;mean=int(safe(det[id]));diff.append(fraction-mean);conditions.append(dict(job_id=id,train=id in p['source_training_ids'],sampled_safe=sum(safe(r) for r in rr),sampled_total=3,deterministic_safe=mean,collision=sum(r['collision'] for r in rr),timeout=sum(not r['success'] and not r['collision'] for r in rr),gap=fraction-mean))
  rng=np.random.default_rng(20261125728);dd=np.asarray(diff);boot=dd[rng.integers(0,18,size=(10000,18))].mean(1);ci=np.quantile(boot,[.025,.975]).tolist();groups={}
  for group in ['train12','valid6']:
   rr=[r for r in conditions if r['train']==(group=='train12')];groups[group]=dict(conditions=len(rr),sampled_safe=sum(r['sampled_safe'] for r in rr),sampled_total=3*len(rr),deterministic_safe=sum(r['deterministic_safe'] for r in rr),gap=float(np.mean([r['gap'] for r in rr])))
  arms[name]=dict(verified=True,model=sm['model'],sampled_safe=sm['success'],sampled_total=54,deterministic_safe=sum(r['deterministic_safe'] for r in conditions),deterministic_total=18,collision=sm['collision'],timeout=sm['timeout'],paired_gap=float(dd.mean()),condition_cluster_95CI=ci,positive_gap_supported=ci[0]>0,groups=groups,conditions=conditions)
 result=dict(state=final['state'],complete=complete,arms=arms,new_learning=0,new_optimizer=0,retained='T698',cost=C.read(O/'LEDGER.json'),not_independent_training_seeds=True,epoch=time.time());C.save(D/'PAIRED_RESULTS.json',result)
 lines=['# T728 frozen sampling versus deterministic mean','',f"State {final['state']}; full independent audits complete={complete}. No learning.",'','| Model | sampled safe /54 | deterministic safe /18 | paired gap | condition-cluster95%CI |','|---|---:|---:|---:|---|']
 for name,v in arms.items():lines.append(f"| {name} | {v.get('sampled_safe')} | {v.get('deterministic_safe')} | {v.get('paired_gap')} | {v.get('condition_cluster_95CI')} |")
 lines+=['','Same fixed18 recovery conditions and owncarry; exact repeats do not add independent samples. Noise trials are not training-seed replications. Positive gap is not deterministic capability, unfamiliar-map generalization or an automatic training instruction. All original failures/models/raw preserved.'];(D/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
 f=C.ROOT/'stage/docs/RESEARCH_STATUS.md';f.write_text(f"2026-11-25 T728冻结最终策略采样/均值对照结束：{final['state']}，完整={complete}；见day_20261125/t728/PAIRED_RESULTS和FINDINGS，0学习，T698保持，无自动新训练。\n\n"+f.read_text());C.save(D/'DEFERRED_TRANSPORT.json',dict(state='REMOTE_PENDING_OFFLINE',new_remote_requests=0));C.save(D/'FINALIZER_DONE.json',dict(state='STOPPED',no_next_science=True,epoch=time.time()))
 subprocess.run(['git','add','--','stage/docs/day_20261125/t728','stage/experiments/t728_frozen_sampling_gap','stage/docs/RESEARCH_STATUS.md','stage/docs/weekend_20261120_23/LEDGER.json'],cwd=C.ROOT,check=True);subprocess.run(['git','commit','-m','Save full frozen-policy sampling/mean paired results and offline receipts'],cwd=C.ROOT,check=True)
if __name__=='__main__':
 try:main()
 except BaseException:C.save(C.DOC/'FINALIZER_FAILURE.json',dict(error=traceback.format_exc(),raw_preserved=True));raise
