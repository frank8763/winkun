"""Postflight-only, immutable-byte analysis. No policy forwards/gradients/native."""
from pathlib import Path
import json,gzip,time,hashlib,collections,math,os,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent;D=ROOT/'stage/docs/day_20261125/t727_postmortem';O=ROOT/'stage/runs/t727_postmortem'
def read(p):return json.loads(Path(p).read_text())
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(folder):return [json.loads(x) for x in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines()]
def safe(r):return bool(r['complete'] and r['success'] and not r['collision'] and ('fullfield_start_pose' not in r['request']['job'] or not r.get('field_boundary',False)))
def summarize(items):
 if not items:return dict(n=0)
 return dict(n=len(items),safe=sum(x['safe'] for x in items),goal=sum(x['goal'] for x in items),collision=sum(x['collision'] for x in items),timeout=sum(x['timeout'] for x in items),goal_but_unsafe=sum(x['goal'] and not x['safe'] for x in items),decisions=sum(x['decisions'] for x in items),suffix_native=sum(x['suffix_native'] for x in items),mean_suffix_decisions=float(np.mean([x['decisions'] for x in items])),mean_start_return=float(np.mean([x['start_return'] for x in items])),mean_decision_return=float(np.mean([x['mean_decision_return'] for x in items])),mean_abs_sample_minus_mean_command=float(np.mean([x['mean_abs_sample_minus_mean_command'] for x in items])),reward_formula_error_max=max(x['reward_formula_error'] for x in items))
def main():
 import subprocess,importlib.util
 spec=importlib.util.spec_from_file_location('t727_postmortem_guard',ROOT/'stage/experiments/t727_joint_rehearsal/run.py');C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)
 C.stopped();C.unit_stopped('stage-t727-offline-finalizer.service');assert read(ROOT/'stage/docs/day_20261125/t727/FINALIZER_DONE.json')['state']=='STOPPED';assert read(ROOT/'stage/runs/t727_joint_rehearsal/FINAL_REPORT.json')['state']=='COMPLETE';assert not O.exists();O.mkdir();start=time.time();plan=read(HERE/'protocol.json');assert start+600<plan['absolute_stop'];save(O/'STARTED.json',dict(pid=os.getpid(),epoch=start,new_native=0,new_optimizer=0))
 def guard():
  assert time.time()<min(start+850,plan['absolute_stop']-5);C.M.resource_wait(plan['absolute_stop'])
  assert C.used(O)<32*2**20 and C.used(ROOT/'stage/runs')<8*2**30
 p=C.root_plan();oldids=set(p['required403_ids']);studies={'MC':ROOT/'stage/runs/t721_credit_assignment','KL':ROOT/'stage/runs/t724_online_rehearsal','joint':ROOT/'stage/runs/t726_joint_training','joint_KL':ROOT/'stage/runs/t727_joint_rehearsal'};folders={k:([r/f'mc1_train{i}' for i in range(3)] if k=='MC' else [r/'train']) for k,r in studies.items()}
 index={};receipts={};input_hashes={};cache={}
 def immutable(path):
  key=str(Path(path));h=sha(path)
  if key in input_hashes:assert input_hashes[key]==h,key
  input_hashes[key]=h
 for fs in folders.values():
  for f in fs:
   assert read(f/'audit.json')['state']=='PASS'
   for file in ['audit.json','summary.json','cases.jsonl.gz']:immutable(f/file)
   for row in rows(f):index[row['path']]=row
 # All shared paths resolved against original first-segment producer too.
 original=ROOT/'stage/runs/t721_credit_assignment/mc1_train0'
 for row in rows(original):index[row['path']]=row
 gamma=p['gamma_native'];training={};all_series={}
 for key,fs in folders.items():
  seq=[];rounds=[]
  for folder in fs:
   sm=read(folder/'summary.json')
   for rec in sm['rounds']:
    guard();current=[]
    for path in rec['training_paths']:
     row=index[path];assert sha(path)==row['sha256'];input_hashes[path]=row['sha256'];condition='old' if row['job_id'] in oldids else 'new'
     with np.load(path,allow_pickle=False) as a:
      k=int(a['recovery_first']);group=condition if condition=='old' else ('new_original' if k==0 else 'new_recovery');rw=a['rewards'][k:].astype(np.float64);nc=a['native_counts'][k:].astype(np.int64);assert not a['ownership'][k:].any();assert len(rw)==len(nc)>0
      returns=np.zeros(len(rw));last=0.
      for i in range(len(rw)-1,-1,-1):last=float(rw[i])+gamma**int(nc[i])*last;returns[i]=last
      goal,coll,timeout=map(bool,[a['end_flags'][-1,1],a['end_flags'][-1,0],a['end_flags'][-1,2]]);N=int(nc.sum());goalxy=a['task_goal_xy'].reshape(-1)[:2];xy=a['poses'][k,:2];d0=float(np.linalg.norm(xy-goalxy));formula=.03*d0-.000002*(1-gamma**N)/(1-gamma)+gamma**(N-1)*(float(goal)-float(coll)-.5*float(timeout));err=abs(formula-float(returns[0]))
      mode=np.clip(a['locations'][k:],-1,1).astype(np.float32);actual=a['actions'][k:];deviation=float(np.abs(mode-actual).mean());saturation=float((a['atom'][k:]!=0).mean())
      item=dict(round=rec['round'],job_id=row['job_id'],condition=group,safe=safe(row),goal=goal,collision=coll,timeout=timeout,decisions=len(rw),suffix_native=N,start_return=float(returns[0]),mean_decision_return=float(returns.mean()),reward_formula_error=err,mean_abs_sample_minus_mean_command=deviation,atom_fraction=saturation,source_path=path,source_SHA=row['sha256'])
     seq.append(item);current.append(item)
    total=sum(z['decisions'] for z in current);oldweight=sum(z['decisions'] for z in current if z['condition']=='old')/total;rounds.append(dict(round=rec['round'],old_episode_fraction=sum(z['condition']=='old' for z in current)/24,old_decision_weight=oldweight,new_original_decision_weight=sum(z['decisions'] for z in current if z['condition']=='new_original')/total,new_recovery_decision_weight=sum(z['decisions'] for z in current if z['condition']=='new_recovery')/total,sampled_safe=sum(z['safe'] for z in current),sampled_old_safe=sum(z['safe'] for z in current if z['condition']=='old'),sampled_new_safe=sum(z['safe'] for z in current if z['condition']!='old'),grouped={g:summarize([z for z in current if z['condition']==g]) for g in ['old','new_original','new_recovery']}))
  training[key]=dict(overall=summarize(seq),groups={g:summarize([x for x in seq if x['condition']==g]) for g in ['old','new_original','new_recovery']},rounds=rounds,last4={g:summarize([x for x in seq if x['round']>=8 and (g=='all' or x['condition']==g)]) for g in ['all','old','new_original','new_recovery']},old_decision_fraction_range=[min(x['old_decision_weight'] for x in rounds),max(x['old_decision_weight'] for x in rounds)])
  all_series[key]=seq
 panels={};paired={};evaldata={}
 for key,root in studies.items():
  panels[key]={};evaldata[key]={}
  for name in ['old403','exposed174','recovery18','prospective24']:
   folder=root/('mc1_'+name if key=='MC' else name)
   if key=='MC' and not folder.exists():
    names=[f for f in root.iterdir() if f.is_dir() and name in f.name and 'mc1' in f.name];assert len(names)==1,(name,[x.name for x in names]);folder=names[0]
   assert read(folder/'audit.json')['state']=='PASS'
   for file in ['summary.json','audit.json','cases.jsonl.gz']:immutable(folder/file)
   fresh=[r for r in rows(folder) if not r.get('exact')];ss={r['job_id'] for r in fresh if safe(r)};panels[key][name]=dict(safe=len(ss),collision=sum(r['collision'] for r in fresh),timeout=sum(not r['success'] and not r['collision'] for r in fresh),total=len(fresh));evaldata[key][name]={r['job_id']:r for r in fresh}
 for key in ['KL','joint','joint_KL']:
  paired[key]={}
  for name in panels[key]:
   current=evaldata[key][name];control=evaldata['MC'][name];cs={i for i,r in current.items() if safe(r)};bs={i for i,r in control.items() if safe(r)};paired[key][name]=dict(gained=sorted(cs-bs),lost=sorted(bs-cs))
 # Compare deterministic new-task regressions: where did trajectories separate?
 pair_drift={}
 for control_key in ['MC','joint','KL']:
  left=evaldata[control_key]['exposed174'];right=evaldata['joint_KL']['exposed174'];lost=[i for i in left if safe(left[i]) and not safe(right[i])];details=[]
  for task in lost:
   guard();a,b=left[task],right[task];assert sha(a['path'])==a['sha256'] and sha(b['path'])==b['sha256'];input_hashes[a['path']]=a['sha256'];input_hashes[b['path']]=b['sha256']
   with np.load(a['path'],allow_pickle=False) as x,np.load(b['path'],allow_pickle=False) as y:
    for f in ['initial_native_integration','task_goal_xy','scene_sha256']:assert np.array_equal(x[f],y[f]),(task,f)
    nx=x['native_counts'].astype(np.int64);ny=y['native_counts'].astype(np.int64);tx=np.r_[0,np.cumsum(nx[:-1])];ty=np.r_[0,np.cumsum(ny[:-1])];both,ix,iy=np.intersect1d(tx,ty,return_indices=True);dist=np.linalg.norm(x['poses'][ix,:2]-y['poses'][iy,:2],axis=1);above=np.flatnonzero(dist>=.01);commanddiff=np.max(np.abs(x['actions'][ix]-y['actions'][iy]),axis=1);act=np.flatnonzero(commanddiff>=.01)
    details.append(dict(job_id=task,first_1cm_divergence_native=int(both[above[0]]) if len(above) else None,first_command_delta01_native=int(both[act[0]]) if len(act) else None,T727_collision=bool(b['collision']),T727_terminal_native=int(ny.sum()),same_initial_native_scene_goal=True))
  pair_drift[control_key]=dict(lost_count=len(lost),details=details)
 result=dict(state='COMPLETE',training=training,panels=panels,paired_vs_MC=paired,deterministic_new_regression_drift=pair_drift,actual_training_reward='discounted potential-shaped goal(+1)/collision(-1)/timeout(-.5) plus time cost, not literal binary safeGOAL probability',PPO_measure='pooled suffix decisions with one pooled advantage mean/std',deployment='deterministic clippedfloat32 mean, training sigma.2 sampled',new_native=0,new_optimizer=0,new_model_forward=0,new_gradients=0,source_count=len(input_hashes),elapsed_seconds=time.time()-start,limitations=['single trainingseed; selection fixed from known results','two-factor allocation x KL; joint allocation halves new exposure','gradient diagnostic selected6points only; Adam and allsteps not covered','sampled-training trajectories belong pre-update models, not final deterministic model','same-state command counterfactual is not autonomous trajectory success'])
 guard()
 for path,h in input_hashes.items():assert sha(path)==h,path
 save(O/'RESULT.json',result);save(D/'ANALYSIS.json',result);save(O/'SOURCE_HASHES.json',input_hashes);save(D/'COMPLETE.json',dict(state='COMPLETE',all_sources_unchanged=True,source_count=len(input_hashes),new_native=0,new_optimizer=0,new_gradients=0,new_model_forward=0,elapsed_seconds=time.time()-start));print(json.dumps(dict(state='COMPLETE',panels=panels,source_count=len(input_hashes),elapsed_seconds=time.time()-start)),flush=True)
if __name__=='__main__':
 try:main()
 except BaseException:
  O.mkdir(exist_ok=True);save(O/'FAILURE.json',dict(error=traceback.format_exc(),raw_preserved=True));raise
