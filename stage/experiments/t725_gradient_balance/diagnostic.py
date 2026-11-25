"""Registered zero-update gradient diagnostics at six fixed saved points."""
from pathlib import Path
import importlib.util,time,json,gzip,os,copy,traceback,fcntl,hashlib
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent;D=ROOT/'stage/docs/day_20261125/t725';O=ROOT/'stage/runs/t725_gradient_balance_diagnostic'
s=importlib.util.spec_from_file_location('t725_prior_controller',ROOT/'stage/experiments/t724_online_rehearsal/run.py');C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
s=importlib.util.spec_from_file_location('t725_prior_learning',ROOT/'stage/experiments/t724_online_rehearsal/t724_learning.py');L=importlib.util.module_from_spec(s);s.loader.exec_module(L)
import sys
sys.path.insert(0,str(ROOT/'stage/experiments/t724_online_rehearsal'));import acquisition_native as RN

def main():
 plan=C.read(HERE/'DIAGNOSTIC_PROTOCOL.json');start=time.time();C.stopped();C.unit_stopped('stage-t724-offline-finalizer.service');assert not O.exists();O.mkdir();C.save(O/'STARTED.json',dict(pid=os.getpid(),epoch=start))
 assert start+300<plan['absolute_stop'];p=C.root_plan();manifest=C.read(p['_input_manifest']['path']);inputs={f:h for f,h,*_ in manifest};inputs.update(plan['extra_inputs']);original_stats={f:[Path(f).stat().st_size,Path(f).stat().st_mtime_ns] for f in inputs}
 for f,h in inputs.items():assert C.sha(f)==h
 outside=C.used(ROOT/'stage/runs')-C.used(O);RN.Base.G._real_affinity(0,set(range(8,16)))
 for t in Path('/proc/self/task').iterdir():RN.Base.G._real_affinity(int(t.name),set(range(8,16)))
 L.torch.set_num_threads(8);L.torch.use_deterministic_algorithms(True)
 def guard():
  assert time.time()<min(start+550,plan['absolute_stop']-5);assert C.used(O)<16*2**20 and outside+C.used(O)<8*2**30;C.M.resource_wait(plan['absolute_stop'])
  for f,ss in original_stats.items():
   st=Path(f).stat();assert [st.st_size,st.st_mtime_ns]==ss,f
 summary=C.read(C.OUT/'train/summary.json');rows=[json.loads(v) for v in gzip.decompress((C.OUT/'train/cases.jsonl.gz').read_bytes()).decode().splitlines()];by={r['path']:r for r in rows};by.update({r['path']:r for r in p['shared_first_round_rows']});replay=L.old_replay(p);records=[];calls=0
 lock=(ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 try:
  for round_index in [0,5,11]:
   rec=summary['rounds'][round_index];obj=L.make(p);L.load(obj,L.read_state(rec['start']));values=[(RN.Base.C.E.N.S.arrays(f),by[f]) for f in rec['training_paths']];data=L.dataset(obj,values,p);n=sum(len(g['adv']) for g in data)
   for point in ['start','trained']:
    L.load(obj,L.read_state(rec[point]));q=obj[0];before=L.digest(L.state(obj));params=list(q.replay_head.parameters());q.zero_grad(set_to_none=True);newloss=0.
    for g in data:
     guard();lp=L.DENSITY(L.location(q,g),g['raw'],g['atoms'],p['raw_sigma']);ratio=(lp-g['old']).exp();loss=-L.torch.minimum(ratio*g['adv'],ratio.clamp(1-p['clip'],1+p['clip'])*g['adv']).sum()/n;loss.backward();newloss+=float(loss.detach())
    gn=L.torch.cat([v.grad.flatten().clone() for v in params]);calls+=1;q.zero_grad(set_to_none=True);oldloss=0.
    for off in range(0,len(replay['x']),1024):
     if off%(16*1024)==0:guard()
     end=min(off+1024,len(replay['x']));err=((q.replay_head(replay['x'][off:end])-replay['y'][off:end])/replay['sigma']).square().sum(1);loss=(err*replay['weight'][off:end]).sum();loss.backward();oldloss+=float(loss.detach())
    go=L.torch.cat([v.grad.flatten().clone() for v in params]);calls+=1;nn=float(gn.norm());on=float(go.norm());dot=float(gn@go);alpha=min(1.,nn/(on+1e-12));combined=gn+go;cap=gn+alpha*go
    record=dict(round=round_index,point=point,new_gradient_norm=nn,old_gradient_norm=on,old_to_new_norm_ratio=on/max(nn,1e-12),cosine=dot/max(nn*on,1e-12),new_loss=newloss,old_KL=oldloss,new_gradient_dot_combined=float(gn@combined),old_gradient_dot_combined=float(go@combined),capped_old_scale=alpha,capped_new_gradient_dot=float(gn@cap),capped_old_gradient_dot=float(go@cap),new_gradient_SHA=L.digest(gn),old_gradient_SHA=L.digest(go))
    q.zero_grad(set_to_none=True);assert before==L.digest(L.state(obj));records.append(record);C.save(O/'PROGRESS.json',dict(completed=len(records),gradient_evaluations=calls,new_optimizer=0,new_native=0,rows=records))
  for f,h in inputs.items():guard();assert C.sha(f)==h
  result=dict(state='COMPLETE',points=records,gradient_evaluations=calls,max_registered_gradient_evaluations=12,new_optimizer=0,new_native=0,new_models_exported=0,all_saved_model_optimizer_state_unchanged=True,elapsed_seconds=time.time()-start)
  C.save(O/'RESULT.json',result);C.save(D/'DIAGNOSTIC_RESULT.json',result);print(json.dumps(result),flush=True)
 finally:fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
if __name__=='__main__':
 try:main()
 except BaseException:C.save(O/'FAILURE.json',dict(error=traceback.format_exc(),raw_preserved=True));raise
