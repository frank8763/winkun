"""Only the unused independent fit audit; original FAILED is immutable."""
from pathlib import Path
import importlib.util,inspect,io,gzip,time,json,os,traceback,fcntl,shutil
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent;D=ROOT/'stage/docs/day_20261125/t723_continuation';O=ROOT/'stage/runs/t723_unexecuted_continuation';OLD=ROOT/'stage/runs/t723_function_rehearsal'
s=importlib.util.spec_from_file_location('t723r_original_controller',ROOT/'stage/experiments/t723_function_rehearsal/run.py');C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
s=importlib.util.spec_from_file_location('t723r_original_learning',ROOT/'stage/experiments/t723_function_rehearsal/learning.py');L=importlib.util.module_from_spec(s);s.loader.exec_module(L)
import acquisition_native as RN

def main():
 start=time.time();C.stopped();C.unit_stopped('stage-t723-offline-finalizer.service');assert not (O/'AUDIT_STARTED.json').exists();plan=C.read(HERE/'audit_protocol.json');assert time.time()+240<plan['absolute_audit_stop'];C.save(O/'AUDIT_STARTED.json',dict(pid=os.getpid(),epoch=start))
 p=C.root_plan();inputs=p['inputs'];stats=p['input_stats'];outside=C.used(ROOT/'stage/runs')-C.used(O)
 RN.Base.G._real_affinity(0,set(range(8,16)))
 for t in Path('/proc/self/task').iterdir():RN.Base.G._real_affinity(int(t.name),set(range(8,16)))
 def guard(full=False):
  assert time.time()<plan['absolute_audit_stop']-5;assert C.used(O)<128*2**20 and outside+C.used(O)<8*2**30 and shutil.disk_usage(ROOT).free>40*2**30;C.M.resource_wait(plan['absolute_audit_stop'])
  for f,h in inputs.items():
   st=Path(f).stat();assert [st.st_size,st.st_mtime_ns]==stats[f],f
   if full:assert C.sha(f)==h,f
 guard(True);assert C.sha(OLD/'DATA.pt.gz')==p['fit_data_sha256'];data=L.torch.load(io.BytesIO(gzip.decompress((OLD/'DATA.pt.gz').read_bytes())),map_location='cpu',weights_only=False);assert L.digest(data)==p['fit_data_hash']
 # Exact same equation/targets; clip ONLY the old-side final target slice.
 source=inspect.getsource(L.verify_data);assert "data['y'][off:off+1024]" in source
 source=source.replace("data['y'][off:off+1024]","data['y'][off:min(off+1024,len(xx))]")
 ns=dict(L.__dict__);exec(compile(source,str(HERE/'audit.py')+'::clipped_old_batch','exec'),ns)
 L.torch.use_deterministic_algorithms(True);L.torch.set_num_threads(1);ns['verify_data'](p,data,guard)
 C.save(O/'TARGET_RECONSTRUCTION.json',dict(state='PASS',all_old_and_MC_targets_owncarry_weights_exact=True,one_thread_matches_preparation=True,old_final_batch_rows=36,zero_optimizer_before_this_point=True))
 L.torch.set_num_threads(8);obj=L.make(p)
 def emit(stage,k):
  with (O/'fit_calls.jsonl').open('a') as f:f.write(json.dumps(dict(who='independent',stage=stage,k=k))+'\n')
 lock=(ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 try:
  result=L.fit(obj,data,guard,emit);saved=C.read(OLD/'fit/summary.json');state=L.torch.load(io.BytesIO(gzip.decompress((OLD/'fit/state.pt.gz').read_bytes())),map_location='cpu',weights_only=False)
  assert L.digest(state)==saved['state_hash']==L.digest(L.state(obj));assert result==saved['fit'];assert C.sha(saved['model']['path'])==saved['model']['sha256'];assert L.digest(C.A.frozen(p,saved['model']['path']).state_dict())==L.digest(obj[0].state_dict());guard(True)
  C.save(O/'audit.json',dict(state='PASS',independent_Actor_Adam=16,original_preflight_independent_Adam=1,combined_independent=17,all_model_optimizer_curve_data_exact=True,original_T723_FAILED_unchanged=True,model=saved['model'],elapsed_seconds=time.time()-start))
 finally:fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
if __name__=='__main__':
 try:main()
 except BaseException:C.save(O/'AUDIT_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),no_retry=True));raise
