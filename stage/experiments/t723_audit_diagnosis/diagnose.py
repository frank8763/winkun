"""Zero-native, zero-optimizer thread arithmetic diagnosis of saved targets."""
from pathlib import Path
import importlib.util,io,gzip,time,json,os
ROOT=Path(__file__).resolve().parents[3];D=ROOT/'stage/docs/day_20261125/t723_audit_diagnosis';O=ROOT/'stage/runs/t723_audit_diagnosis'
s=importlib.util.spec_from_file_location('t723_diagnosis_controller',ROOT/'stage/experiments/t723_function_rehearsal/run.py');C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
s=importlib.util.spec_from_file_location('t723_diagnosis_learning',ROOT/'stage/experiments/t723_function_rehearsal/learning.py');L=importlib.util.module_from_spec(s);s.loader.exec_module(L)
import acquisition_native as RN
start=time.time();C.stopped();C.unit_stopped('stage-t723-offline-finalizer.service');assert not O.exists();O.mkdir();p=C.root_plan();C.M.resource_wait(time.time()+120);RN.Base.G._real_affinity(0,set(range(8,16)))
for t in Path('/proc/self/task').iterdir():RN.Base.G._real_affinity(int(t.name),set(range(8,16)))
assert C.sha(C.OUT/'DATA.pt.gz')==p['fit_data_sha256'];data=L.torch.load(io.BytesIO(gzip.decompress((C.OUT/'DATA.pt.gz').read_bytes())),map_location='cpu',weights_only=False);assert L.digest(data)==p['fit_data_hash'];q=L.A.frozen(p,p['learner_initial']['path']);x=data['x'][:1024];saved=data['y'][:1024];values={}
with L.torch.no_grad():
 for n in [8,1,1]:
  L.torch.set_num_threads(n);values.setdefault(str(n),[]).append(q.replay_head(x).clone())
full=[];L.torch.set_num_threads(1)
with L.torch.no_grad():
 for off in range(0,81956,1024):
  assert time.time()<start+115;end=min(off+1024,81956);full.append(L.torch.equal(q.replay_head(data['x'][off:end]),data['y'][off:end]))
a=values['1'][0];b=values['8'][0]
result=dict(state='DIAGNOSED' if L.torch.equal(a,saved) and not L.torch.equal(b,saved) else 'UNRESOLVED',saved_matches_1thread=L.torch.equal(a,saved),saved_matches_8thread=L.torch.equal(b,saved),one_thread_repeat_exact=L.torch.equal(a,values['1'][1]),eight_vs_saved_max_abs=float((b-saved).abs().max()),eight_vs_saved_unequal_elements=int((b!=saved).sum()),all_old403_targets_1thread_exact=all(full),zero_optimizer=True,zero_native=True,original_data_SHA=p['fit_data_sha256'],elapsed_seconds=time.time()-start)
C.save(O/'RESULT.json',result);C.save(D/'RESULT.json',result);print(json.dumps(result))
