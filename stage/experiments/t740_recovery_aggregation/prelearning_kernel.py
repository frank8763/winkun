"""Actual one-step nominal kernel, three roles, before native registration.

Uses the first of two authorized discarded Actor calls per role. The second is
reserved for real qualified recovery data after its native audit; never repeats.
"""
from pathlib import Path
import sys,importlib.util,time,json,traceback,os
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t740_kernel_controller',HERE/'run.py');C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
sys.path.insert(0,str(HERE));import bc_learning as L

def main():
    started=time.time();deadline=started+240;C.old_stopped();C.unit_stopped(C.UNIT);C.unit_stopped('stage-t740-preflight-loader.service')
    assert C.read(C.DOC/'PREFLIGHT.json')['state']=='PASS' and not (C.DOC/'PRELEARNING_KERNEL.json').exists() and not (C.OUT/'fit_calls.jsonl').exists()
    p=C.read(C.OUT/'prepared.json');assert p['learning_window_authorized'];os.sched_setaffinity(0,{15});L.torch.set_num_threads(1);L.torch.use_deterministic_algorithms(True)
    import mujoco
    mujoco.mj_step=lambda *a,**k:(_ for _ in ()).throw(AssertionError('No kernel preflight native'))
    def guard():assert time.time()<min(deadline,p['absolute_learning_stop'])-5;C.C.resources()
    nominal={}
    for src in p['demo_sources']:
        guard();assert C.sha(src['path'])==src['sha256']
        with L.np.load(src['path'],allow_pickle=False) as a:nominal[src['id']]=dict(id=src['id'],first=0,x=L.torch.tensor(a['states'],dtype=L.torch.float64),y=L.torch.tensor(a['actions'],dtype=L.torch.float64))
    data=L.slots(p,nominal,{},set(),'nominal_control');results=[];states=[];times=[]
    for who in ['live','shadow','independent']:
        obj=L.make(p);begin=time.time()
        def event(kind,stage,k):
            guard()
            with (C.OUT/'fit_calls.jsonl').open('a') as f:f.write(json.dumps(dict(who=who,round='discarded_preflight_nominal_control',kind=kind,stage=stage,k=k))+'\n')
        results.append(L.fit(obj,data,p,guard,event,steps=1));times.append(time.time()-begin);states.append(L.digest(L.state(obj)))
        restored=L.make(p);L.load(restored,L.state(obj));assert L.digest(L.state(restored))==states[-1]
    assert results[0]==results[1]==results[2] and len(set(states))==1
    step=max(times);assert step*256*1.3+120<3600 and step*128*1.3+90<2100
    C.save(C.DOC/'PRELEARNING_KERNEL.json',dict(state='PASS',nominal_three_roles_exact=True,Actor_each=1,Value=0,new_native=0,full_optimizer_resume_exact=True,step_seconds=times,state_hash=states[0],trace=results[0],elapsed_seconds=time.time()-started))
    (C.DOC/'PRELEARNING_CALLS.jsonl').write_text((C.OUT/'fit_calls.jsonl').read_text())
    print('T740_ACTUAL_BC_KERNEL_PASS',flush=True)
if __name__=='__main__':
    try:main()
    except BaseException:C.save(C.DOC/'PRELEARNING_KERNEL_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
