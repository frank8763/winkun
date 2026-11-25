from pathlib import Path
import importlib.util,io,gzip,json,time,os,copy,subprocess,traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t729_prepare_controller',HERE/'run.py');C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
import t729_learning as L
import sys
sys.path.insert(0,str(HERE))
import acquisition_native as RN

def main():
 start=time.time();C.old_stopped();C.unit_stopped(C.UNIT);assert not C.OUT.exists();C.OUT.mkdir();RN.Base.G._real_affinity(0,set(range(8,16)));L.torch.set_num_threads(8);L.torch.use_deterministic_algorithms(True)
 # Native stepping is forbidden in all preparation processes except cancellation probe.
 import mujoco
 mujoco.mj_step=lambda *a,**k:(_ for _ in ()).throw(AssertionError('No preparation physics'))
 s=importlib.util.spec_from_file_location('t729_prior_protocol',C.ROOT/'stage/experiments/t727_joint_rehearsal/run.py');P=importlib.util.module_from_spec(s);s.loader.exec_module(P);p=dict(P.root_plan());p.update(C.read(C.DOC/'AUTHORIZATION.json'))
 p.update(old_KL_weight=1.,gae_lambda=1.,rounds=12,round_start=0,previous_child=None,arm='mc_replay',max_bytes=1664*2**20,child_bytes=512*2**20,admission_bytes=int(9.5*2**30),new_learning=True,new_RL=True,max_Actor_Adam_each=100,max_Value_Adam_each=100,new_Actor_Adam_each=100,new_Value_Adam_each=100)
 p['learner_objectives']={'safe_terminal_target':'undiscounted_terminal_safe_GOAL_PPO_with_fixed_old_mean_penalty','sigma_annealing':'original_discounted_shaped_reward_PPO_with_fixed_old_mean_penalty'}
 p['checkpoint_sampling_configuration']='each_model_contains_actual_raw_sigma_for_next_rollout_or_final_deployment'
 p['old_KL_weight']=1.;schedule=p['joint_rounds'];control=C.ROOT/'stage/runs/t726_joint_training/train';assert C.read(control/'audit.json')['state']=='PASS';source=C.read(control/'summary.json');rows=[json.loads(x) for x in gzip.decompress((control/'cases.jsonl.gz').read_bytes()).decode().splitlines()];by={r['path']:r for r in rows};by.update({r['path']:r for r in p['shared_first_round_rows']});shared=[by[f] for f in source['rounds'][0]['training_paths']];assert len(shared)==24
 p['shared_first_round_rows']=shared;p['joint_train_max_physics']=sum(sum(j['case']['step_cap'] for j in r['jobs'])+sum(r['jobs'][i]['case']['step_cap'] for i in r['exact_positions']) for r in schedule[1:]);p['control_receipt_files']=[str(control/n) for n in ['summary.json','audit.json','cases.jsonl.gz']]+[str(C.ROOT/'stage/runs/t726_joint_training/FINAL_REPORT.json'),str(C.ROOT/'stage/docs/day_20261125/t726/PAIRED_RESULTS.json')]
 p['control_receipt_files'] += [r['path'] for r in rows if r.get('exact') and r['reference_path'] in source['rounds'][0]['training_paths']]
 def bound(j):
  raw=1360*((j['case']['step_cap']+99)//100)+4488;return raw+raw//4096+raw//16384+65536
 p['job_file_bounds']={}
 for jobs in [r['jobs'] for r in schedule]+[v['jobs']+v['exact_jobs'] for v in p['panels'].values()]:
  for j in jobs:p['job_file_bounds'][j['id']]=max(p['job_file_bounds'].get(j['id'],0),bound(j))
 storage=sum(sum(bound(j) for j in r['jobs'])+sum(bound(r['jobs'][i]) for i in r['exact_positions']) for r in schedule)+sum(sum(bound(j) for j in v['jobs']+v['exact_jobs']) for v in p['panels'].values())+12*11*2**20+96*2**20
 assert storage==856753223 and storage<p['max_bytes']//2;storage*=2;used=C.used(C.ROOT/'stage/runs');assert used+p['max_bytes']+128*2**20<int(9.5*2**30)
 C.admission(p,C.schedule(p),1800+300)
 ledger=C.read(C.C.WEEKEND/'LEDGER.json')
 for key,extra,cap in [('physics',2*38731761,1500000000),('commands',2596,45000),('science_seconds',2*10050+1800+600,180000),('audit_seconds',3780,18000)]:assert ledger[key]+extra<=cap,(key,ledger[key],extra,cap)
 def guard():assert time.time()<min(start+1750,p['absolute_learning_stop']-3300);C.M.resource_wait(p['absolute_all_stop'])
 guard();L.verify_old_targets(p,guard)
 values=[]
 for r in p['shared_first_round_rows']:
  guard();assert C.sha(r['path'])==r['sha256'];a=RN.Base.C.E.N.S.arrays(r['path']);RN.inspect(p,a,r);values.append((a,r))
 q=C.A.frozen(p,p['learner_initial']['path']);assert all(r['policy_hash']==q.phash() for a,r in values)
 results={}
 for arm in ['safe_terminal_target','sigma_annealing']:
  toy=dict(p,epochs=2,arm=arm,raw_sigma=[.2,.2]);result=[];states=[]
  for who in ['live','shadow','independent']:
   obj=L.make(toy)
   def emit(kind,stage,k):
    with (C.DOC/'PREFLIGHT_CALLS.jsonl').open('a') as f:f.write(json.dumps(dict(who=who,arm=arm,kind=kind,stage=stage,k=k))+'\n')
   result.append(L.fit(obj,values,toy,guard,emit));states.append(L.digest(L.state(obj)))
  assert result[0]==result[1]==result[2] and states[0]==states[1]==states[2];assert result[0]['Actor_Adam']==2 and result[0]['Value_Adam']==2
  data=L.dataset(L.make(toy),values,toy)
  if arm=='safe_terminal_target':
   for g,(_,row) in zip(data,values):
    expected=float(row['complete'] and row['success'] and not row['collision'] and ('fullfield_start_pose' not in row['request']['job'] or not row.get('field_boundary',False)))
    assert L.torch.equal(g['target'],L.torch.full_like(g['target'],expected))
  results[arm]=dict(trace=result[0],state_hash=states[0])
 # Sigma is serialized independently of the trainable weights. No optimizer in these transition tests.
 obj=L.make(dict(p,arm='sigma_annealing'));before=L.state(obj);L.set_sigma(obj,'sigma_annealing',11);assert L.fixed(obj[0])==L.digest({k:v for k,v in before['actor'].items() if not k.startswith('replay_head.')})
 model=L.export(obj[0],dict(p,export_sigma=L.sigma('sigma_annealing',11)),C.OUT/'sigma_loader_probe.pt.gz');loaded=C.A.frozen(p,model['path']);assert loaded.phash()==model['policy_hash'] and loaded.p['raw_sigma']==L.sigma('sigma_annealing',11)
 L.load(obj,before);assert L.digest(L.state(obj))==L.digest(before)
 fixture=values[0][0];feature=L.features(loaded,fixture);assert L.np.isfinite(L.DENSITY(L.location(loaded,feature),L.torch.tensor(fixture['raw_actions']),L.torch.tensor(fixture['atom']),loaded.p['raw_sigma']).detach().numpy()).all()
 bad=copy.deepcopy(values[0][0]);bad['actions'][0,0]=L.np.float32(.123456)
 try:RN.inspect(p,bad,values[0][1])
 except AssertionError:pass
 else:raise AssertionError('Corrupt payload accepted')
 folder=C.OUT/'worker_preflight';folder.mkdir();wp=dict(p,out=str(folder),native_stop_epoch=time.time()+90,max_physics=1000);ctx=RN.Base.G.R.M.mp.get_context('spawn');counts=ctx.RawArray('q',8);a,b=ctx.Pipe();child=ctx.Process(target=RN.worker,args=(b,0,wp,counts));child.start();b.close()
 try:
  assert a.poll(40);assert a.recv()['state']=='READY' and os.sched_getaffinity(child.pid)=={8};a.send(dict(model=p['learner_initial']['path'],job=p['joint_rounds'][0]['jobs'][0],seed=None,query=False,cancel_probe=True));assert a.poll(20);assert a.recv()['state']=='CANCEL_PASS' and sum(counts)==0;a.send(dict(model=model['path'],job=p['joint_rounds'][0]['jobs'][0],seed=None,query=False,cancel_probe=True));assert a.poll(20);assert a.recv()['state']=='CANCEL_PASS' and sum(counts)==0;a.send(None);child.join(10);assert child.exitcode==0
 finally:
  if child.is_alive():child.terminate();child.join(5)
  a.close()
 test=C.OUT/'helper_preflight';test.mkdir();(C.DOC/'helper_preflight').mkdir();C.save(test/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(test/'status.json',dict(child_pid=None));cmd=['systemd-run','--user','--unit=stage-t729-helper-test','--collect','--wait','--pipe','--property=Type=exec','--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M','--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={C.ROOT}','/usr/bin/python3',str(HERE/'run.py'),'helper','preflight'];v=subprocess.run(cmd,capture_output=True,text=True);assert v.returncode==0,v.stderr
 for k in ['inputs','input_stats','_input_manifest','_study_data','schedule']:p.pop(k,None)
 C.save(C.DOC/'STORAGE_BOUND.json',dict(full_structural_upper=storage,own_max_bytes=p['max_bytes'],global_used=used,extra_margin_after_own=int(9.5*2**30)-used-p['max_bytes'],no_deletions=True));C.save(C.OUT/'prepared.json',p);C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',new_native=0,discarded_Actor_Value_Adam_each=4,live_shadow_independent_exact=True,all24shared_owncarry_density_payload=True,per_arm_fits=results,terminal_binary_targets_exact=True,sigma_checkpoint_worker_loader=True,sigma_restore_state_exact=True,same_original_MC_optimizer=True,real_worker_zero_native=True,actual_helper=True,corrupt_red=True,storage_worst_bytes=storage,elapsed_seconds=time.time()-start))
 print('T729_PREFLIGHT_PASS',flush=True)
if __name__=='__main__':
 try:main()
 except BaseException:C.save(C.DOC/('PREPARATION_FAILURE_'+str(time.time_ns())+'.json'),dict(error=traceback.format_exc(),originals_preserved=True,no_retry=True));raise
