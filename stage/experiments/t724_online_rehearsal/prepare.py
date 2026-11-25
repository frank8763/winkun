from pathlib import Path
import importlib.util,io,gzip,json,time,os,copy,subprocess,traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t724_prepare_controller',HERE/'run.py');C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
import t724_learning as L
import sys
sys.path.insert(0,str(HERE))
import acquisition_native as RN

def main():
 start=time.time();C.old_stopped();C.unit_stopped(C.UNIT);assert not C.OUT.exists() or not any(C.OUT.iterdir());C.OUT.mkdir(exist_ok=True);RN.Base.G._real_affinity(0,set(range(8,16)));L.torch.set_num_threads(8);L.torch.use_deterministic_algorithms(True)
 # Native stepping is forbidden in all preparation processes except cancellation probe.
 import mujoco
 mujoco.mj_step=lambda *a,**k:(_ for _ in ()).throw(AssertionError('No preparation physics'))
 s=importlib.util.spec_from_file_location('t724_prior_protocol',C.ROOT/'stage/experiments/t723_function_rehearsal/run.py');P=importlib.util.module_from_spec(s);s.loader.exec_module(P);p=dict(P.root_plan());p.update(C.read(C.DOC/'AUTHORIZATION.json'))
 p.update(old_KL_weight=1.,gae_lambda=1.,rounds=12,round_start=0,previous_child=None,arm='mc_replay',max_bytes=1536*2**20,child_bytes=640*2**20,admission_bytes=8*2**30,new_learning=True,new_RL=True,max_Actor_Adam_each=50,max_Value_Adam_each=50,new_Actor_Adam_each=50,new_Value_Adam_each=50)
 p['old_replay_data']=dict(path=str(P.OUT/'DATA.pt.gz'),sha256=P.sha(P.OUT/'DATA.pt.gz'))
 control=C.ROOT/'stage/runs/t721_credit_assignment/mc1_train0';assert C.read(control/'audit.json')['state']=='PASS';summary=C.read(control/'summary.json');records=summary['rounds'];rows=[json.loads(x) for x in gzip.decompress((control/'cases.jsonl.gz').read_bytes()).decode().splitlines()];by={r['path']:r for r in rows};p['shared_first_round_rows']=[by[f] for f in records[0]['training_paths']];p['MC_control_model']=C.read(C.ROOT/'stage/runs/t721_credit_assignment/mc1_train2/summary.json')['model']
 p['control_receipt_files']=[str(control/'summary.json'),str(control/'audit.json'),str(control/'cases.jsonl.gz'),str(C.ROOT/'stage/docs/overnight_20261124_25/t721/PAIRED_RESULTS.json')]+[r['path'] for r in rows if r.get('exact') and r['reference_path'] in records[0]['training_paths']]
 assert len(p['shared_first_round_rows'])==24 and len(p['control_receipt_files'])==16
 bound=1088*1210052+24*4*2**20+12*3*2**20+64*2**20;assert bound<p['max_bytes'];assert C.used(C.ROOT/'stage/runs')+p['max_bytes']+128*2**20<8*2**30
 def guard():assert time.time()<min(C.read(C.DOC/'PREPARATION_BOUND.json')['absolute_stop'],p['absolute_learning_stop']-3300);C.M.resource_wait(p['absolute_all_stop'])
 guard();L.verify_old_targets(p,guard)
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
 assert result[0]==result[1]==result[2] and states[0]==states[1]==states[2];assert result[0]['trace'][0]['old_raw_Gaussian_KL']==0 and result[0]['trace'][1]['old_raw_Gaussian_KL']>0
 bad=copy.deepcopy(values[0][0]);bad['actions'][0,0]=L.np.float32(.123456)
 try:RN.inspect(p,bad,values[0][1])
 except AssertionError:pass
 else:raise AssertionError('Corrupt payload accepted')
 folder=C.OUT/'worker_preflight';folder.mkdir();wp=dict(p,out=str(folder),native_stop_epoch=time.time()+90,max_physics=1000);ctx=RN.Base.G.R.M.mp.get_context('spawn');counts=ctx.RawArray('q',8);a,b=ctx.Pipe();child=ctx.Process(target=RN.worker,args=(b,0,wp,counts));child.start();b.close()
 try:
  assert a.poll(40);assert a.recv()['state']=='READY' and os.sched_getaffinity(child.pid)=={8};a.send(dict(model=p['learner_initial']['path'],job=p['panels']['old403']['jobs'][0],seed=None,query=False,cancel_probe=True));assert a.poll(20);assert a.recv()['state']=='CANCEL_PASS' and sum(counts)==0;a.send(None);child.join(10);assert child.exitcode==0
 finally:
  if child.is_alive():child.terminate();child.join(5)
  a.close()
 test=C.OUT/'helper_preflight';test.mkdir();(C.DOC/'helper_preflight').mkdir();C.save(test/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(test/'status.json',dict(child_pid=None));cmd=['systemd-run','--user','--unit=stage-t724-helper-test','--collect','--wait','--pipe','--property=Type=exec','--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M','--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={C.ROOT}','/usr/bin/python3',str(HERE/'run.py'),'helper','preflight'];v=subprocess.run(cmd,capture_output=True,text=True);assert v.returncode==0,v.stderr
 for k in ['inputs','input_stats','_input_manifest','_study_data','schedule']:p.pop(k,None)
 C.save(C.OUT/'prepared.json',p);C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',new_native=0,discarded_Actor_Value_Adam_each=2,live_shadow_independent_exact=True,old_KL_zero_at_parent_positive_after_update=True,all_old_targets_full_partialbatch_exact=True,all24shared_owncarry_density_payload=True,real_worker_zero_native=True,actual_helper=True,corrupt_red=True,storage_worst_bytes=bound,elapsed_seconds=time.time()-start))
 print('T724_PREFLIGHT_PASS',flush=True)
if __name__=='__main__':
 try:main()
 except BaseException:C.save(C.DOC/('PREPARATION_FAILURE_'+str(time.time_ns())+'.json'),dict(error=traceback.format_exc(),originals_preserved=True,no_retry=True));raise
