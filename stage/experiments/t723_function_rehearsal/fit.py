from pathlib import Path
import sys,importlib.util,os,time,io,gzip,json,fcntl
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('T723_fit_controller',HERE/'run.py');C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
_ls=importlib.util.spec_from_file_location('t723_function_learning',HERE/'learning.py');L=importlib.util.module_from_spec(_ls);_ls.loader.exec_module(L)
import acquisition_native as RN

def event(who):
    def emit(stage,k):
        with (C.OUT/'fit_calls.jsonl').open('a') as f:f.write(json.dumps(dict(who=who,stage=stage,k=k))+'\n')
    return emit

def main(mode):
    p=C.root_plan();C.verify(p,force=True);folder=C.OUT/'fit';RN.Base.G._real_affinity(0,set(range(8,16)))
    for t in Path('/proc/self/task').iterdir():RN.Base.G._real_affinity(int(t.name),set(range(8,16)))
    L.torch.set_num_threads(8);L.torch.use_deterministic_algorithms(True)
    # Warm up threads then verify all native OS threads actually cover8..15.
    L.torch.mm(L.torch.ones((256,256),dtype=L.torch.float64),L.torch.ones((256,256),dtype=L.torch.float64))
    masks={t.name:sorted(os.sched_getaffinity(int(t.name))) for t in Path('/proc/self/task').iterdir()};assert all(v==list(range(8,16)) for v in masks.values());C.save(folder/(mode+'_THREAD_AFFINITY.json'),masks)
    assert C.sha(C.OUT/'DATA.pt.gz')==p['fit_data_sha256'];data=L.torch.load(io.BytesIO(gzip.decompress((C.OUT/'DATA.pt.gz').read_bytes())),map_location='cpu',weights_only=False);assert L.digest(data)==p['fit_data_hash']
    started=time.time();limit=p['fit_main_seconds'] if mode=='fit' else p['fit_audit_seconds']
    def guard():C.verify(p);assert time.time()<min(started+limit,p['absolute_learning_stop'] if mode=='fit' else p['absolute_all_stop'])-5
    lock=(C.ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        if mode=='fit_audit':L.verify_data(p,data,guard)
        obj=L.make(p);result=L.fit(obj,data,guard,event('live' if mode=='fit' else 'independent'));model=None
        if mode=='fit':
            model=L.export(obj[0],folder/'proposal.pt.gz');state=L.state(obj);b=io.BytesIO();L.torch.save(state,b);blob=gzip.compress(b.getvalue(),mtime=0);assert len(blob)<4*2**20;(folder/'state.pt.gz').write_bytes(blob)
            shadow=L.make(p);other=L.fit(shadow,data,guard,event('shadow'));assert result==other and L.digest(state)==L.digest(L.state(shadow))
            C.save(folder/'summary.json',dict(state='COMPLETE',pid=os.getpid(),model=model,fit=result,state_hash=L.digest(state),data_hash=L.digest(data),new_native=0,new_RL=0,elapsed_seconds=time.time()-started))
        else:
            saved=C.read(folder/'summary.json');state=L.torch.load(io.BytesIO(gzip.decompress((folder/'state.pt.gz').read_bytes())),map_location='cpu',weights_only=False);assert L.digest(state)==saved['state_hash']==L.digest(L.state(obj));assert result==saved['fit'];model=saved['model'];assert C.sha(model['path'])==model['sha256'];assert L.digest(C.A.frozen(p,model['path']).state_dict())==L.digest(obj[0].state_dict());C.save(folder/'audit.json',dict(state='PASS',independent_Actor_Adam=16,all_model_optimizer_curve_data_exact=True,independent_all_targets_owncarry_and_weights_rebuilt=True,new_native=0,new_RL=0))
        C.verify(p,force=True)
    finally:fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
if __name__=='__main__':main(sys.argv[1])
