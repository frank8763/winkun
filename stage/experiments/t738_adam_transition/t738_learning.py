"""Only Actor Adam state is reset at the existing BC boundary."""
from pathlib import Path
import copy,importlib.util,sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'stage/experiments/t735_plastic_acquisition'))
import t735_learning as Previous
torch,np,digest=Previous.torch,Previous.np,Previous.digest
state,load,write_state,read_state,export=Previous.state,Previous.load,Previous.write_state,Previous.read_state,Previous.export

def make(p):
    obj=Previous.make(p);boundary=Previous.read_state(p['bc_boundary_state']);Previous.load(obj,boundary)
    q,v,old_ao,vo=obj
    assert q.phash()==p['bc_model']['policy_hash']
    assert digest(q.state_dict())==digest(boundary['actor'])
    assert digest(v.state_dict())==digest(boundary['value'])
    assert old_ao.state and all(int(s['step'])==256 for s in old_ao.state.values())
    ao=torch.optim.Adam(q.parameters(),**copy.deepcopy(old_ao.defaults))
    assert not ao.state and ao.defaults==old_ao.defaults
    def options(optimizer):
        return [{k:copy.deepcopy(v) for k,v in g.items() if k!='params'} for g in optimizer.param_groups]
    assert options(ao)==options(old_ao)
    assert [id(w) for w in ao.param_groups[0]['params']]==[id(w) for w in old_ao.param_groups[0]['params']]
    assert digest(vo.state_dict())==digest(boundary['value_opt'])
    return q,v,ao,vo

def data(p,guard):
    values=[];demos=[]
    for row in p['shared_training_rows']:
        guard();assert Previous.B.sha(row['path'])==row['sha256']
        import acquisition_native as RN
        arr=RN.Base.C.E.N.S.arrays(row['path'])
        assert row['loaded_model_sha256']==p['bc_model']['sha256']
        values.append((arr,row))
    for row in p['demo_sources']:
        guard();assert Previous.B.sha(row['path'])==row['sha256']
        with np.load(row['path'],allow_pickle=False) as a:
            demos.append(dict(id=row['id'],x=torch.tensor(a['states'],dtype=torch.float64),y=torch.tensor(a['actions'],dtype=torch.float64)))
    assert len(values)==24 and len(demos)==12
    assert {r['job_id'] for a,r in values}=={g['id'] for g in demos}==set(p['training_ids'])
    return values,demos

def measure(obj,frozen,demos,p,guard):
    q=obj[0];ratios=[];deltas=[];kls=[];advantages=[];demo=0.
    with torch.no_grad():
        for g in frozen:
            guard();mu,_=Previous.sequence(q,g['x']);mu=mu[g['first']:]
            delta=Previous.Density.density(mu,g['raw'],g['atoms'] if 'atoms' in g else g['atom'],p['raw_sigma'])-g['old']
            ratios.append(delta.exp());deltas.append(delta);advantages.append(g['adv'])
            kls.append(.5*((mu-g['start_location'])/mu.new_tensor(p['raw_sigma'])).square().sum(-1))
        ratio=torch.cat(ratios);delta=torch.cat(deltas);adv=torch.cat(advantages);kl=torch.cat(kls)
        pg=float(-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean())
        for g in demos:
            guard();mu,_=Previous.sequence(q,g['x']);demo+=float(Previous.action_loss(mu,g['y']).mean())/12
    return dict(policy_loss=pg,demo_loss=demo,combined_loss=pg+.1*demo,
        raw_Gaussian_KL=float(kl.mean()),augmented_sample_KL=float(((ratio-1)-delta).mean()),
        clip_fraction=float(((ratio-1).abs()>.2).double().mean()),ratio_min=float(ratio.min()),ratio_max=float(ratio.max()))

def fit(obj,values,demos,p,guard,event,epochs=None):
    frozen=Previous.dataset(obj,values,p)
    with torch.no_grad():
        for g in frozen:
            loc,_=Previous.sequence(obj[0],g['x']);g['start_location']=loc[g['first']:].detach().clone()
    measures=[dict(after_Actor_steps=0,metrics=measure(obj,frozen,demos,p,guard))]
    def emit(kind,stage,k):
        event(kind,stage,k)
        if kind=='actor' and stage=='AFTER':
            measures.append(dict(after_Actor_steps=k+1,metrics=measure(obj,frozen,demos,p,guard)))
    result=Previous.fit(obj,values,demos,p,guard,emit,rnd=0,epochs=epochs)
    return dict(fit=result,post_step_measurements=measures,only_variable='reset_Actor_Adam_state',
        inherited_Value_and_optimizer=True,checkpoint_selected='fixed_last_Actor_step',
        old_control_training_audit='MISSING_UNCHANGED')
