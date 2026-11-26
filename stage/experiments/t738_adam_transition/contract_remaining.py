"""Zero-update preparation permitted after learning deadline; never fit here."""
from pathlib import Path
import copy,gzip,importlib.util,json,sys,time,traceback
HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('t738_contract_controller',HERE/'run.py');C=importlib.util.module_from_spec(sp);sp.loader.exec_module(C)
sys.path.insert(0,str(HERE));import t738_learning as L
import acquisition_native as RN

def main():
    started=time.time();deadline=1795691180.0;C.old_stopped();C.unit_stopped(C.UNIT)
    assert C.OUT.exists() and (C.DOC/'CONTRACT_FAILURE.json').exists()
    C.unit_stopped('stage-t738-contract.service');RN.Base.G._real_affinity(0,{15});L.torch.set_num_threads(1)
    def forbidden(*a,**kw):raise AssertionError('T738contract forbids gradients,optimizer,native')
    import mujoco
    mujoco.mj_step=forbidden;L.torch.Tensor.backward=forbidden;L.torch.autograd.grad=forbidden;L.torch.optim.Adam.step=forbidden
    def guard():
        assert time.time()<deadline
        C.C.resources()
    p=C.read(C.ROOT/'stage/runs/t735_plastic_acquisition/protocol.json');p.update(C.read(p['_study_data']['path']))
    for k in ['inputs','input_stats','_input_manifest','_study_data','schedule']:p.pop(k,None)
    auth=C.read(C.DOC/'AUTHORIZATION.json');p.update(auth)
    train=C.ROOT/'stage/runs/t735_plastic_acquisition/train';boundary=C.read(train/'BC.json')
    p['bc_model']=boundary['model'];p['bc_boundary_state']=boundary['state'];p['learner_initial']=p['learner_initial']
    p.update(new_RL=True,new_learning=True,max_bytes=96*2**20,child_bytes=48*2**20,max_Actor_Adam_each=5,max_Value_Adam_each=5,
        epochs=4,rounds=1,arm='reset_Actor_Adam',demo_lambda0=.1,demo_decay=.95,clip=.2,actor_lr=.0003,value_lr=.001)
    rows=[json.loads(x) for x in gzip.decompress((train/'cases.jsonl.gz').read_bytes()).decode().splitlines()]
    p['shared_training_rows']=[r for r in rows if r['role']=='fresh0'];assert len(p['shared_training_rows'])==24
    prior=C.read(C.ROOT/'stage/runs/t736_frozen_acquisition_probe/protocol.json');prior.update(C.read(prior['_study_data']['path']))
    panel=copy.deepcopy(prior['panels']['bc']);p['panels']=dict(reset_actor_adam=panel)
    p['job_file_bounds']=prior['job_file_bounds']
    obj=L.make(p);assert not obj[2].state
    actor_hash=L.digest(obj[0].state_dict());value_hash=L.digest(obj[1].state_dict());value_opt=L.digest(obj[3].state_dict())
    guard();values,demos=L.data(p,guard)
    for a,r in values:
        guard();RN.inspect(p,a,r)
    # No backwards/steps; initial frozen targets and own-carry forward must match.
    frozen=L.Previous.dataset(obj,values,p)
    with L.torch.no_grad():
        for g in frozen:
            mu,_=L.Previous.sequence(obj[0],g['x']);g['start_location']=mu[g['first']:]
    metrics=L.measure(obj,frozen,demos,p,guard)
    assert abs(metrics['policy_loss'])<1e-10 and metrics['raw_Gaussian_KL']==0
    assert L.digest(obj[0].state_dict())==actor_hash and L.digest(obj[1].state_dict())==value_hash and L.digest(obj[3].state_dict())==value_opt
    assert not obj[2].state
    bound=2*sum(p['job_file_bounds'][j['id']] for j in panel['jobs'])+3*6*2**20+3*3*2**20+16*2**20
    assert bound<p['max_bytes']
    used=C.used(C.ROOT/'stage/runs');assert used+p['max_bytes']+128*2**20<p['admission_bytes']
    C.save(C.OUT/'contract_prepared.json',p)
    C.save(C.DOC/'CONTRACT.json',dict(state='PASS_ZERO_UPDATE_NOT_LEARNING_PREFLIGHT',new_native=0,new_gradients=0,new_optimizer=0,
        actor_BC_exact=True,Actor_Adam_state_empty=True,Value_and_optimizer_exact=True,all24_saved_histories_payload_verified=True,
        initial_proxy=metrics,raw_output_storage_upper=bound,own_max_bytes=p['max_bytes'],observed_runs_bytes=used,
        actual_seconds=time.time()-started,learning_window_authorized=False))
    print(json.dumps(C.read(C.DOC/'CONTRACT.json')),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'CONTRACT_REMAINING_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),new_native=0,new_optimizer=0,new_gradients=0));raise
