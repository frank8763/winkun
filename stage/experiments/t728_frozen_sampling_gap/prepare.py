from pathlib import Path
import sys,importlib.util,json,gzip,copy,time,os,subprocess,traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t728_prepare_controller',HERE/'run.py');C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
sys.path.insert(0,str(HERE));import acquisition_native as RN
A,np,torch=C.A,C.A.np,C.A.torch

def main():
 start=time.time();C.old_stopped();C.unit_stopped(C.UNIT);assert not C.OUT.exists();C.OUT.mkdir();RN.Base.G._real_affinity(0,{15});torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 import mujoco
 def forbidden(*a,**k):raise AssertionError('T728 forbids native and all optimizer steps during preflight')
 mujoco.mj_step=forbidden;torch.optim.Adam.step=forbidden;torch.optim.LBFGS.step=forbidden
 spec=importlib.util.spec_from_file_location('t728_prior_protocol',C.ROOT/'stage/experiments/t727_joint_rehearsal/run.py');P=importlib.util.module_from_spec(spec);spec.loader.exec_module(P);p=dict(P.root_plan());draft=C.read(C.ROOT/'stage/docs/day_20261125/t727_postmortem/NEXT_FROZEN_PROBE_DRAFT.json');p.update(C.read(C.DOC/'AUTHORIZATION.json'));p.update(models=draft['models'],max_bytes=224*2**20,child_bytes=128*2**20,admission_bytes=8*2**30,new_learning=False,new_RL=False,new_Value=0,new_optimizer=0,max_Actor_Adam_each=0,max_Value_Adam_each=0);jobs=draft['conditions'];assert len(jobs)==18
 p['source_training_ids']=sorted({j['id'] for j in p['training_jobs']});p['source_validation_ids']=p['validation_ids'];p['shared_first_round_rows']=[];p['control_receipt_files']=[];panels={};checks=[]
 def guard():assert time.time()<start+280;C.M.resource_wait(p['absolute_all_stop'])
 rawtotal=0
 for name,model in p['models'].items():
  guard();assert C.sha(model['path'])==model['sha256'];q=A.frozen(p,model['path']);assert q.phash()==model['policy_hash'] and q.p['raw_sigma']==[.2,.2]
  root=C.ROOT/('stage/runs/t721_credit_assignment/mc1_recovery18' if name=='MC' else 'stage/runs/t727_joint_rehearsal/recovery18');assert C.read(root/'audit.json')['state']=='PASS';sm=C.read(root/'summary.json');assert sm['model']==model
  rr=[json.loads(x) for x in gzip.decompress((root/'cases.jsonl.gz').read_bytes()).decode().splitlines()];fresh=[r for r in rr if not r.get('exact')];assert len(fresh)==18 and {r['job_id'] for r in fresh}=={j['id'] for j in jobs}
  by={r['job_id']:r for r in fresh}
  for j in jobs:
   r=by[j['id']];assert r['request']['job']==j and C.sha(r['path'])==r['sha256'];arr=RN.Base.C.E.N.S.arrays(r['path']);RN.inspect(p,arr,r);p['control_receipt_files'].append(r['path'])
  panels[name]=dict(jobs=[copy.deepcopy(j) for rep in range(3) for j in jobs],exact_jobs=[copy.deepcopy(j) for rep in range(3) for j in jobs],common_seeds=[[20261125727,rep,i] for rep in range(3) for i in range(18)],deterministic_rows=fresh,baseline_rows=fresh)
  p['control_receipt_files'] += [str(root/f) for f in ['summary.json','audit.json','cases.jsonl.gz']]
  bad=copy.deepcopy(arr);bad['actions'][0,0]=np.float32(.123456)
  try:RN.inspect(p,bad,r)
  except AssertionError:pass
  else:raise AssertionError('Corruptprefix accepted')
  checks.append(dict(name=name,model_SHA=model['sha256'],deterministic_control_safe=sm['success'],all18_same_job_prefix_and_payload=True))
 p['panels']=panels
 for _ in p['models']:
  for j in jobs:
   raw=1360*((j['case']['step_cap']+99)//100)+4488;rawtotal+=6*(raw+raw//4096+raw//16384+65536)
 assert rawtotal==148239192 and rawtotal+16*2**20<p['max_bytes'];used=C.used(C.ROOT/'stage/runs');assert used+p['max_bytes']+128*2**20<8*2**30
 folder=C.OUT/'worker_preflight';folder.mkdir();wp=dict(p,out=str(folder),native_stop_epoch=time.time()+90,max_physics=1000);ctx=RN.Base.G.R.M.mp.get_context('spawn');counts=ctx.RawArray('q',8);a,b=ctx.Pipe();child=ctx.Process(target=RN.worker,args=(b,0,wp,counts));child.start();b.close()
 try:
  assert a.poll(40);assert a.recv()['state']=='READY' and os.sched_getaffinity(child.pid)=={8}
  for model in p['models'].values():
   a.send(dict(model=model['path'],job=jobs[0],seed=[20261125727,0,0],query=False,cancel_probe=True));assert a.poll(20);assert a.recv()['state']=='CANCEL_PASS' and sum(counts)==0
  a.send(None);child.join(10);assert child.exitcode==0
 finally:
  if child.is_alive():child.terminate();child.join(5)
  a.close()
 test=C.OUT/'helper_preflight';test.mkdir();(C.DOC/'helper_preflight').mkdir();C.save(test/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(test/'status.json',dict(child_pid=None));cmd=['systemd-run','--user','--unit=stage-t728-helper-test','--collect','--wait','--pipe','--property=Type=exec','--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M','--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={C.ROOT}','/usr/bin/python3',str(HERE/'run.py'),'helper','preflight'];v=subprocess.run(cmd,capture_output=True,text=True);assert v.returncode==0,v.stderr
 for k in ['inputs','input_stats','_input_manifest','_study_data','schedule']:p.pop(k,None)
 (C.DOC/'PREFLIGHT_CALLS.jsonl').touch(exist_ok=False);C.save(C.OUT/'prepared.json',p);C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',models=checks,zero_native=True,zero_optimizer=True,both_actual_worker_loaders_cancelled=True,actual_helper=True,all36full_deterministic_control_payloads=True,corrupt_prefix_red=True,raw_structural_full_bound=rawtotal,own_max_bytes=p['max_bytes'],global_used=used,elapsed_seconds=time.time()-start));print('T728_PREFLIGHT_PASS',flush=True)
if __name__=='__main__':
 try:main()
 except BaseException:C.save(C.DOC/'PREPARATION_FAILURE.json',dict(error=traceback.format_exc(),originals_preserved=True,no_retry=True));raise
