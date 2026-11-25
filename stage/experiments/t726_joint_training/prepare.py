from pathlib import Path
import importlib.util,io,gzip,json,time,os,copy,subprocess,traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t726_prepare_controller',HERE/'run.py');C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
import t726_learning as L
import sys
sys.path.insert(0,str(HERE))
import acquisition_native as RN

def main():
 start=time.time();C.old_stopped();C.unit_stopped(C.UNIT);assert not C.OUT.exists() or not any(C.OUT.iterdir());C.OUT.mkdir(exist_ok=True);RN.Base.G._real_affinity(0,set(range(8,16)));L.torch.set_num_threads(8);L.torch.use_deterministic_algorithms(True)
 # Native stepping is forbidden in all preparation processes except cancellation probe.
 import mujoco
 mujoco.mj_step=lambda *a,**k:(_ for _ in ()).throw(AssertionError('No preparation physics'))
 s=importlib.util.spec_from_file_location('t726_prior_protocol',C.ROOT/'stage/experiments/t724_online_rehearsal/run.py');P=importlib.util.module_from_spec(s);s.loader.exec_module(P);p=dict(P.root_plan());p.update(C.read(C.DOC/'AUTHORIZATION.json'))
 p.update(old_KL_weight=0.,gae_lambda=1.,rounds=12,round_start=0,previous_child=None,arm='mc_replay',max_bytes=832*2**20,child_bytes=512*2**20,admission_bytes=8*2**30,new_learning=True,new_RL=True,max_Actor_Adam_each=50,max_Value_Adam_each=50,new_Actor_Adam_each=50,new_Value_Adam_each=50)
 schedule=C.read(C.ROOT/'stage/docs/day_20261125/t725/JOINT_TRAINING_FIXED_SCHEDULE_DRAFT.json')['schedule']
 control=C.ROOT/'stage/runs/t721_credit_assignment/mc1_train0';assert C.read(control/'audit.json')['state']=='PASS';source=C.read(control/'summary.json');rows=[json.loads(x) for x in gzip.decompress((control/'cases.jsonl.gz').read_bytes()).decode().splitlines()];by={r['path']:r for r in rows};allfirst=[by[f] for f in source['rounds'][0]['training_paths']];shared=[r for r in allfirst if (r['job_id'],int(r['request']['job'].get('recovery_first',0))) in {(j['id'],int(j.get('recovery_first',0))) for j in schedule[0]['new_jobs']}];assert len(shared)==12
 for rec in schedule:
  rec['seeds']=[]
  for i,j in enumerate(rec['jobs']):
   if i%2==0:seed=[p['seed'],1000+rec['round'],i//2]
   else:
    matches=[k for k,v in enumerate([a for pair in zip(p['training_original_jobs'],p['training_jobs']) for a in pair]) if (v['id'],int(v.get('recovery_first',0)))==(j['id'],int(j.get('recovery_first',0)))];assert len(matches)==1;seed=[p['seed'],rec['round'],matches[0]]
   rec['seeds'].append(seed)
 p['joint_rounds']=schedule;p['shared_first_round_rows']=shared;p['training_ids']=sorted({j['id'] for rec in schedule for j in rec['jobs']});p['MC_control_model']=C.read(C.ROOT/'stage/runs/t721_credit_assignment/mc1_train2/summary.json')['model']
 p['joint_train_max_physics']=sum(sum(j['case']['step_cap'] for j in r['jobs'])+sum(r['jobs'][i]['case']['step_cap'] for i in r['exact_positions']) for r in schedule)-sum(r['request']['job']['case']['step_cap'] for r in shared)
 p['control_receipt_files']=[str(control/n) for n in ['summary.json','audit.json','cases.jsonl.gz']]+[str(C.ROOT/'stage/runs/t724_online_rehearsal'/n) for n in ['FINAL_REPORT.json','train/audit.json']]
 def bound(j):
  raw=1360*((j['case']['step_cap']+99)//100)+4488;return raw+raw//4096+raw//16384+65536
 p['job_file_bounds']={}
 for jobs in [r['jobs'] for r in schedule]+[v['jobs']+v['exact_jobs'] for v in p['panels'].values()]:
  for j in jobs:p['job_file_bounds'][j['id']]=max(p['job_file_bounds'].get(j['id'],0),bound(j))
 storage=sum(sum(bound(j) for j in r['jobs'])+sum(bound(r['jobs'][i]) for i in r['exact_positions']) for r in schedule)+sum(sum(bound(j) for j in v['jobs']+v['exact_jobs']) for v in p['panels'].values())+12*11*2**20+96*2**20
 assert storage==856753223 and storage<p['max_bytes'];used=C.used(C.ROOT/'stage/runs');assert used+p['max_bytes']+128*2**20<8*2**30
 def guard():assert time.time()<min(C.read(C.DOC/'PREPARATION_BOUND.json')['absolute_stop'],p['absolute_learning_stop']-3300);C.M.resource_wait(p['absolute_all_stop'])
 guard()
 values=[]
 for r in p['shared_first_round_rows']:
  guard();assert C.sha(r['path'])==r['sha256'];a=RN.Base.C.E.N.S.arrays(r['path']);RN.inspect(p,a,r);values.append((a,r))
 q=C.A.frozen(p,p['learner_initial']['path']);assert all(r['policy_hash']==q.phash() for a,r in values)
 toy=dict(p,epochs=2);result=[];states=[]
 for who in ['live','shadow','independent']:
  obj=L.make(toy)
  def emit(kind,stage,k):
   with (C.DOC/'PREFLIGHT_CALLS.jsonl').open('a') as f:f.write(json.dumps(dict(who=who,kind=kind,stage=stage,k=k))+'\n')
  result.append(L.fit(obj,values[:2],toy,guard,emit));states.append(L.digest(L.state(obj)))
 assert result[0]==result[1]==result[2] and states[0]==states[1]==states[2];assert result[0]['Actor_Adam']==2 and result[0]['Value_Adam']==2
 bad=copy.deepcopy(values[0][0]);bad['actions'][0,0]=L.np.float32(.123456)
 try:RN.inspect(p,bad,values[0][1])
 except AssertionError:pass
 else:raise AssertionError('Corrupt payload accepted')
 folder=C.OUT/'worker_preflight';folder.mkdir();wp=dict(p,out=str(folder),native_stop_epoch=time.time()+90,max_physics=1000);ctx=RN.Base.G.R.M.mp.get_context('spawn');counts=ctx.RawArray('q',8);a,b=ctx.Pipe();child=ctx.Process(target=RN.worker,args=(b,0,wp,counts));child.start();b.close()
 try:
  assert a.poll(40);assert a.recv()['state']=='READY' and os.sched_getaffinity(child.pid)=={8};a.send(dict(model=p['learner_initial']['path'],job=p['joint_rounds'][0]['jobs'][0],seed=None,query=False,cancel_probe=True));assert a.poll(20);assert a.recv()['state']=='CANCEL_PASS' and sum(counts)==0;a.send(None);child.join(10);assert child.exitcode==0
 finally:
  if child.is_alive():child.terminate();child.join(5)
  a.close()
 test=C.OUT/'helper_preflight';test.mkdir();(C.DOC/'helper_preflight').mkdir();C.save(test/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(test/'status.json',dict(child_pid=None));cmd=['systemd-run','--user','--unit=stage-t726-helper-test','--collect','--wait','--pipe','--property=Type=exec','--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M','--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={C.ROOT}','/usr/bin/python3',str(HERE/'run.py'),'helper','preflight'];v=subprocess.run(cmd,capture_output=True,text=True);assert v.returncode==0,v.stderr
 for k in ['inputs','input_stats','_input_manifest','_study_data','schedule']:p.pop(k,None)
 C.save(C.DOC/'STORAGE_BOUND.json',dict(full_structural_upper=storage,own_max_bytes=p['max_bytes'],global_used=used,extra_margin_after_own=8*2**30-used-p['max_bytes'],no_deletions=True));C.save(C.OUT/'prepared.json',p);C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',new_native=0,discarded_Actor_Value_Adam_each=2,live_shadow_independent_exact=True,all12shared_owncarry_density_payload=True,same_original_MC_optimizer=True,real_worker_zero_native=True,actual_helper=True,corrupt_red=True,storage_worst_bytes=storage,elapsed_seconds=time.time()-start))
 print('T726_PREFLIGHT_PASS',flush=True)
if __name__=='__main__':
 try:main()
 except BaseException:C.save(C.DOC/('PREPARATION_FAILURE_'+str(time.time_ns())+'.json'),dict(error=traceback.format_exc(),originals_preserved=True,no_retry=True));raise
