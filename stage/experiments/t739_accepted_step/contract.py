"""No gradients/Adam/native: source inventory, full-history and rollback fixtures."""
from pathlib import Path
import importlib.util,sys,time,copy,traceback
HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('t739_contract_controller',HERE/'run.py');C=importlib.util.module_from_spec(sp);sp.loader.exec_module(C)
sys.path.insert(0,str(HERE));import t739_learning as L
sys.path.insert(0,str(HERE));import acquisition_native as RN

def main():
    started=time.time();deadline=started+180;C.old_stopped();C.unit_stopped(C.UNIT)
    assert not C.OUT.exists();C.OUT.mkdir()
    RN.Base.G._real_affinity(0,{15});L.torch.set_num_threads(1)
    def forbidden(*a,**kw):raise AssertionError('Contract forbids gradients,optimizer,native')
    import mujoco
    mujoco.mj_step=forbidden;L.torch.Tensor.backward=forbidden;L.torch.autograd.grad=forbidden;L.torch.optim.Adam.step=forbidden
    def guard():
        assert time.time()<deadline;C.C.resources()
    p=C.read(C.ROOT/'stage/runs/t738_adam_transition/protocol.json');p.update(C.read(p['_study_data']['path']))
    for k in ['inputs','input_stats','_input_manifest','_study_data','schedule']:p.pop(k,None)
    p.update(max_bytes=128*2**20,child_bytes=64*2**20,epochs=4,rounds=1,arm='accepted_step',
        max_Actor_Adam_each=5,max_Value_Adam_each=5,backtrack_factors=list(L.FACTORS),min_loss_decrease=1e-8,max_per_ID_latent_KL=.01)
    p['panels']={'accepted_step':p['panels']['reset_actor_adam']}
    obj=L.make(p);before=L.digest(L.state(obj));values,demos=L.data(p,guard)
    for a,r in values:guard();RN.inspect(p,a,r)
    frozen=L.Previous.dataset(obj,values,p);reference=L.locations(obj[0],frozen,guard)
    begin=time.time();metrics=L.objective(obj[0],frozen,demos,p,guard,reference=reference,step_reference=reference)
    forward_seconds=time.time()-begin
    assert abs(metrics['policy_loss'])<1e-10 and all(x['BC']==x['preproposal']==0 for x in metrics['per_ID_KL'].values())
    assert L.digest(L.state(obj))==before
    # Nonempty optimizer state fixtures, without a single optimizer call.
    q=L.torch.nn.Linear(2,1).double();ao=L.torch.optim.Adam(q.parameters(),lr=.1,foreach=False,fused=False)
    for w in q.parameters():ao.state[w]=dict(step=L.torch.tensor(3.),exp_avg=L.torch.ones_like(w)*.2,exp_avg_sq=L.torch.ones_like(w)*.03)
    snap=lambda:L.digest(dict(actor=q.state_dict(),optimizer=ao.state_dict()))
    original=snap()
    def proposal():
        with L.torch.no_grad():
            for w in q.parameters():w.add_(.1);ao.state[w]['step'].add_(1);ao.state[w]['exp_avg'].add_(.2)
    x=L.transaction(q,ao,proposal,lambda f:({'test':'reject'},False));assert not x['accepted'] and snap()==original
    try:L.transaction(q,ao,proposal,lambda f:(_ for _ in ()).throw(ValueError('intentional_contract_exception')))
    except ValueError:pass
    else:raise AssertionError('Exception was swallowed')
    assert snap()==original
    x=L.transaction(q,ao,proposal,lambda f:({'test':'accept'},f==.25));assert x['accepted'] and x['factor']==.25
    assert all(float(ao.state[w]['step'])==4 for w in q.parameters())
    bound=2*sum(p['job_file_bounds'][j['id']] for j in p['panels']['accepted_step']['jobs'])+3*6*2**20+3*3*2**20+32*2**20
    assert bound<p['max_bytes'];used=C.used(C.ROOT/'stage/runs');assert used+p['max_bytes']+p['margin_bytes']<p['admission_bytes']
    C.save(C.OUT/'contract_prepared.json',p)
    C.save(C.DOC/'CONTRACT.json',dict(state='PASS_ZERO_UPDATE_NOT_LEARNING_PREFLIGHT',new_native=0,new_gradients=0,new_optimizer=0,
        initial_full24history_12demo=metrics,forward_seconds=forward_seconds,complete_Adam_reject_exception_rollback=True,
        scaled_parameter_accept_one_moment_transition=True,all_buffers_and_original_actor_exact=True,raw_storage_bound=bound,
        own_max_bytes=p['max_bytes'],observed_runs_bytes=used,actual_seconds=time.time()-started,
        still_missing=['actual_gradient_finite_difference','actual_red_proposal','three_role_optimizer_preflight','worker_helper_preflight','new_group_learning_window']))
    print('T739_ZERO_UPDATE_CONTRACT_PASS',flush=True)
if __name__=='__main__':
    try:main()
    except BaseException:C.save(C.DOC/'CONTRACT_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),new_gradients=0,new_optimizer=0,new_native=0));raise
