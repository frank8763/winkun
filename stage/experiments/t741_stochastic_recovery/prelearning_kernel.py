"""One actual nominal step per role; live/shadow run on disjoint Stage cores."""
from pathlib import Path
import sys,importlib.util,time,json,traceback,os,subprocess
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t741_kernel_controller',HERE/'run.py');C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
sys.path.insert(0,str(HERE));import bc_learning as L

def one(who,cpu):
    p=C.read(C.OUT/'prepared.json');deadline=min(time.time()+180,p['absolute_learning_stop']);os.sched_setaffinity(0,{cpu});L.torch.set_num_threads(1);L.torch.use_deterministic_algorithms(True)
    import mujoco
    mujoco.mj_step=lambda *a,**k:(_ for _ in ()).throw(AssertionError('No kernel preflight native'))
    def guard():assert time.time()<deadline-5;C.C.resources()
    nominal={}
    for src in p['demo_sources']:
        guard();assert C.sha(src['path'])==src['sha256']
        with L.np.load(src['path'],allow_pickle=False) as a:nominal[src['id']]=dict(id=src['id'],first=0,x=L.torch.tensor(a['states'],dtype=L.torch.float64),y=L.torch.tensor(a['actions'],dtype=L.torch.float64))
    data=L.slots(p,nominal,{},set(),'nominal_control');obj=L.make(p);begin=time.time()
    def event(kind,stage,k):
        guard()
        with (C.OUT/'fit_calls.jsonl').open('a') as f:f.write(json.dumps(dict(who=who,round='discarded_preflight_nominal_control',kind=kind,stage=stage,k=k))+'\n')
    trace=L.fit(obj,data,p,guard,event,steps=1);elapsed=time.time()-begin;state=L.digest(L.state(obj));restored=L.make(p);L.load(restored,L.state(obj));assert L.digest(L.state(restored))==state
    masks={t.name:sorted(os.sched_getaffinity(int(t.name))) for t in Path('/proc/self/task').iterdir()};assert all(v==[cpu] for v in masks.values())
    C.save(C.OUT/('KERNEL_'+who+'.json'),dict(trace=trace,state_hash=state,step_seconds=elapsed,CPU=cpu,thread_masks=masks,full_optimizer_resume=True))

def main():
    started=time.time();C.old_stopped();C.unit_stopped(C.UNIT);assert C.read(C.DOC/'PREFLIGHT.json')['state']=='PASS' and not (C.DOC/'PRELEARNING_KERNEL.json').exists() and not (C.OUT/'fit_calls.jsonl').exists()
    children=[]
    try:
        for who,cpu in [('live',14),('shadow',15)]:
            log=(C.OUT/('KERNEL_'+who+'.log')).open('xb');child=subprocess.Popen([str(C.ROOT/'run_stage.sh'),str(HERE/'prelearning_kernel.py'),'one',who,str(cpu)],stdout=log,stderr=log);log.close();children.append(child)
        for child in children:child.wait(timeout=180);assert child.returncode==0,child.returncode
        one('independent',15)
    finally:
        for child in children:
            if child.poll() is None:child.terminate();child.wait(timeout=5)
    rows=[C.read(C.OUT/('KERNEL_'+who+'.json')) for who in ['live','shadow','independent']]
    assert rows[0]['trace']==rows[1]['trace']==rows[2]['trace'] and len({r['state_hash'] for r in rows})==1
    times=[r['step_seconds'] for r in rows];step=max(times);assert step*192*1.3+120<3000 and step*96*1.3+90<1500
    C.save(C.DOC/'PRELEARNING_KERNEL.json',dict(state='PASS',nominal_three_roles_exact=True,actual_parallel_processes_CPU14_15=True,Actor_each=1,Value=0,new_native=0,full_optimizer_resume_exact=True,step_seconds=times,state_hash=rows[0]['state_hash'],trace=rows[0]['trace'],actual_seconds=time.time()-started))
    (C.DOC/'PRELEARNING_CALLS.jsonl').write_text((C.OUT/'fit_calls.jsonl').read_text());print('T741_PARALLEL_ACTUAL_KERNEL_PASS',flush=True)
if __name__=='__main__':
    try:
        if len(sys.argv)>1:one(sys.argv[2],int(sys.argv[3]))
        else:main()
    except BaseException:C.save(C.DOC/('PRELEARNING_KERNEL_FAILURE_'+str(os.getpid())+'.json'),dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
