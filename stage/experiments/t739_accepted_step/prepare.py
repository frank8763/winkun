"""Actual optimizer preflight only after an explicit valid learning window."""
from pathlib import Path
import importlib.util,sys,os,json,time,subprocess,traceback
HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('t739_prepare_controller',HERE/'run.py');C=importlib.util.module_from_spec(sp);sp.loader.exec_module(C)
sys.path.insert(0,str(HERE));import t739_learning as L
sys.path.insert(0,str(HERE));import acquisition_native as RN

def main():
    started=time.time();C.old_stopped();C.unit_stopped(C.UNIT)
    auth=C.read(C.DOC/'AUTHORIZATION.json')
    assert auth['learning_window_authorized'] and time.time()+2400<auth['absolute_learning_stop']
    assert C.read(C.DOC/'CONTRACT.json')['state']=='PASS_ZERO_UPDATE_NOT_LEARNING_PREFLIGHT'
    assert not (C.DOC/'PREFLIGHT_CALLS.jsonl').exists()
    p=C.read(C.OUT/'contract_prepared.json');p.update(auth)
    deadline=min(started+420,p['absolute_learning_stop']-1980)
    def guard():
        assert time.time()<deadline
        C.C.resources()
    guard();RN.Base.G._real_affinity(0,{15});L.torch.set_num_threads(1);L.torch.use_deterministic_algorithms(True)
    import mujoco
    mujoco.mj_step=lambda *a,**k:(_ for _ in ()).throw(AssertionError('No preflight native'))
    values,demos=L.data(p,guard)
    for a,r in values:guard();RN.inspect(p,a,r)
    calls=C.DOC/'PREFLIGHT_CALLS.jsonl';calls.touch();results=[];states=[]
    # Gradient direction must be a descent direction of this exact full-history objective.
    obj=L.make(p);frozen=L.Previous.dataset(obj,values,p);obj[2].zero_grad(set_to_none=True)
    initial=L.objective(obj[0],frozen,demos,p,guard,backward=True)
    gradient=[w.grad.detach().clone() for w in obj[0].parameters()]
    norm=L.torch.sqrt(sum(g.square().sum() for g in gradient));assert float(norm)>0
    direction=[-g/norm for g in gradient];saved={k:v.detach().clone() for k,v in obj[0].state_dict().items()}
    vals=[];epsilon=1e-6
    for sign in [-1,1]:
        obj[0].load_state_dict(saved)
        with L.torch.no_grad():
            for w,d in zip(obj[0].parameters(),direction):w.add_(sign*epsilon*d)
        vals.append(L.objective(obj[0],frozen,demos,p,guard)['combined_loss'])
    numerical=(vals[1]-vals[0])/(2*epsilon);analytic=-float(norm)
    assert numerical<0 and abs(numerical-analytic)<=.02*abs(analytic)+1e-5,(numerical,analytic)
    obj[0].load_state_dict(saved);assert L.digest(obj[0].state_dict())==L.digest(saved)
    C.save(C.DOC/'GRADIENT_CHECK.json',dict(analytic=analytic,central_difference=numerical,epsilon=epsilon,initial=initial,new_Adam=0))
    del obj,frozen

    for who in ['live','shadow','independent']:
        guard();obj=L.make(p)
        def event(kind,stage,k):
            guard()
            with calls.open('a') as f:f.write(json.dumps(dict(who=who,kind=kind,stage=stage,k=k))+'\n')
        results.append(L.fit(obj,values,demos,p,guard,event,epochs=1));states.append(L.digest(L.state(obj)))
        clone=L.make(p);L.load(clone,L.state(obj));assert L.digest(L.state(clone))==states[-1]
    assert results[0]==results[1]==results[2] and len(set(states))==1
    assert all(int(v['step'])==1 for v in obj[2].state.values())
    assert all(r['trace'][0]['accepted'] for r in results),'No admissible first proposal: fixed design stops'
    assert not results[0]['trace'][0]['candidates'][0]['accepted'],'Expected uncontrolled large-step red fixture did not reproduce'
    # Actual Actor with real nonempty Adam state: reject/exception must restore both.
    actual=L.state(obj);before=L.digest(actual)
    def fake_proposal():
        with L.torch.no_grad():
            for w in obj[0].parameters():w.add_(.1)
            for st in obj[2].state.values():st['step'].add_(1);st['exp_avg'].add_(.1)
    tx=L.transaction(obj[0],obj[2],fake_proposal,lambda f:({'fixture':'reject'},False));assert not tx['accepted'] and L.digest(L.state(obj))==before
    try:L.transaction(obj[0],obj[2],fake_proposal,lambda f:(_ for _ in ()).throw(ValueError('intentional_preflight_exception')))
    except ValueError:pass
    else:raise AssertionError('Exception swallowed')
    assert L.digest(L.state(obj))==before

    folder=C.OUT/'worker_preflight';folder.mkdir();wp=dict(p,out=str(folder),native_stop_epoch=deadline,max_physics=1000)
    ctx=RN.Base.G.R.M.mp.get_context('spawn');counts=ctx.RawArray('q',8);left,right=ctx.Pipe();child=ctx.Process(target=RN.worker,args=(right,0,wp,counts));child.start();right.close()
    try:
        assert left.poll(30);assert left.recv()['state']=='READY' and os.sched_getaffinity(child.pid)=={8}
        left.send(dict(model=p['bc_model']['path'],job=p['panels']['accepted_step']['jobs'][0],seed=None,query=False,cancel_probe=True))
        assert left.poll(20);assert left.recv()['state']=='CANCEL_PASS' and sum(counts)==0
        left.send(None);child.join(10);assert child.exitcode==0
    finally:
        if child.is_alive():child.terminate();child.join(5)
        left.close()
    test=C.OUT/'helper_preflight';test.mkdir();(C.DOC/'helper_preflight').mkdir()
    C.save(test/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(test/'status.json',dict(child_pid=None))
    cmd=['systemd-run','--user','--unit=stage-t739-helper-test','--collect','--wait','--pipe','--property=Type=exec','--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M','--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={C.ROOT}','/usr/bin/python3',str(HERE/'run.py'),'helper','preflight']
    r=subprocess.run(cmd,capture_output=True,text=True,timeout=15);assert r.returncode==0,r.stderr
    guard();C.save(C.OUT/'prepared.json',p)
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',initial_BC_actor_Value_exact=True,full_history_loss_per_ID_KL_guard=True,
        live_shadow_independent_exact=True,full_optimizer_resume_exact=True,preflight_Actor_each=1,preflight_Value_each=1,
        complete24source_payloads=True,real_worker_zero_native=True,actual_helper=True,new_native=0,
        gradient_finite_difference=True,first_uncontrolled_proposal_rejected=True,first_controlled_proposal_accepted=True,
        nonempty_real_Adam_rejection_exception_rollback_exact=True,preflight_result=results[0],elapsed_seconds=time.time()-started))
    ledger=C.read(C.C.WEEKEND/'LEDGER.json');entry=next(x for x in ledger['new_thursday_experiments'] if x['id']=='T739_PREPARATION')
    entry.update(state='COMPLETE_PREFLIGHT',actual_preflight_Actor_each=1,actual_preflight_Value_each=1,actual_preflight_seconds=time.time()-started)
    C.save(C.C.WEEKEND/'LEDGER.json',ledger);print('T739_PREFLIGHT_PASS',flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'PREPARATION_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
