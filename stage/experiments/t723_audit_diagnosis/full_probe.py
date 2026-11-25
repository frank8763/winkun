from pathlib import Path
import importlib.util,io,gzip,time,json
ROOT=Path(__file__).resolve().parents[3];D=ROOT/'stage/docs/day_20261125/t723_audit_diagnosis';O=ROOT/'stage/runs/t723_audit_diagnosis'
s=importlib.util.spec_from_file_location('t723_full_probe_controller',ROOT/'stage/experiments/t723_function_rehearsal/run.py');C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
s=importlib.util.spec_from_file_location('t723_full_probe_learning',ROOT/'stage/experiments/t723_function_rehearsal/learning.py');L=importlib.util.module_from_spec(s);s.loader.exec_module(L)
import acquisition_native as RN
start=time.time();C.stopped();C.unit_stopped('stage-t723-offline-finalizer.service');RN.Base.G._real_affinity(0,set(range(8,16)));p=C.root_plan();data=L.torch.load(io.BytesIO(gzip.decompress((C.OUT/'DATA.pt.gz').read_bytes())),map_location='cpu',weights_only=False);old=L.torch.load(io.BytesIO(gzip.decompress(Path(p['raw_old_feature_data']['path']).read_bytes())),map_location='cpu',weights_only=False);x=old['x'][old['groups']<403];q=L.A.frozen(p,p['learner_initial']['path']);results={}
with L.torch.no_grad():
 for n in [8,1]:
  L.torch.set_num_threads(n);bad=[];maximum=0.
  for off in range(0,len(x),1024):
   actual=q.replay_head(x[off:off+1024]);target=data['y'][off:min(off+1024,len(x))];diff=float((actual-target).abs().max());maximum=max(maximum,diff)
   if not L.torch.equal(actual,target):bad.append(dict(offset=off,count=int((actual!=target).sum()),max_abs=diff))
  results[str(n)]=dict(mismatching_batches=bad,max_abs=maximum,all_exact=not bad)
r=dict(state='DIAGNOSED_UNCLIPPED_FINAL_OLD_BATCH' if results['1']['all_exact'] else 'UNRESOLVED',original_last_actual_rows=len(x)%1024,original_last_target_rows=len(data['y'][len(x)//1024*1024:len(x)//1024*1024+1024]),threads=results,zero_optimizer=True,zero_native=True,elapsed_seconds=time.time()-start);C.save(O/'FULL_PROBE.json',r);C.save(D/'FULL_PROBE.json',r);print(json.dumps(r))
