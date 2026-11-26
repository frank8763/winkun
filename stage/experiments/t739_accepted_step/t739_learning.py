"""Fixed four Adam proposals; full causal-history loss/KL acceptance.

A scaled accepted displacement retains its one proposal's Adam moments. All
rejection/exception paths restore complete Actor and optimizer states. This is
an engineering qualification, not natural gradient or a retention guarantee.
"""
from pathlib import Path
import copy,sys,math
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'stage/experiments/t738_adam_transition'))
import t738_learning as Initial
Previous=Initial.Previous
torch,np,digest=Initial.torch,Initial.np,Initial.digest
make,data,state,load,write_state,read_state,export=Initial.make,Initial.data,Initial.state,Initial.load,Initial.write_state,Initial.read_state,Initial.export
sys.path.insert(0,str(Path(__file__).resolve().parent))
FACTORS=(1.,.5,.25,.125,.0625,.03125,.015625)

def locations(q,frozen,guard):
    result=[]
    with torch.no_grad():
        for g in frozen:
            guard();mu,_=Previous.sequence(q,g['x']);result.append(mu[g['first']:].detach().clone())
    return result

def objective(q,frozen,demos,p,guard,backward=False,reference=None,step_reference=None):
    count=sum(len(g['adv']) for g in frozen);pg=0.;demo=0.;per_id={};max_kl=0.
    with torch.set_grad_enabled(backward):
        for i,g in enumerate(frozen):
            guard();mu,_=Previous.sequence(q,g['x']);mu=mu[g['first']:]
            delta=Previous.Density.density(mu,g['raw'],g['atom'],p['raw_sigma'])-g['old']
            ratio=delta.exp();assert torch.isfinite(ratio).all()
            term=-torch.minimum(ratio*g['adv'],ratio.clamp(1-p['clip'],1+p['clip'])*g['adv']).sum()/count
            if backward:term.backward()
            pg+=float(term.detach())
            if reference is not None:
                with torch.no_grad():
                    sig=mu.new_tensor(p['raw_sigma'])
                    bc=.5*((mu-reference[i])/sig).square().sum(-1)
                    step=.5*((mu-step_reference[i])/sig).square().sum(-1)
                    assert torch.isfinite(bc).all() and torch.isfinite(step).all()
                    entry=per_id.setdefault(g['id'],dict(n=0,BC_sum=0.,step_sum=0.))
                    entry['n']+=len(mu);entry['BC_sum']+=float(bc.sum());entry['step_sum']+=float(step.sum())
                    max_kl=max(max_kl,float(bc.max()),float(step.max()))
        demo=Previous.demo_loss(q,demos,guard,backward,p['demo_lambda0'])
    result=dict(policy_loss=pg,weighted_demo_loss=demo,combined_loss=pg+demo)
    assert all(math.isfinite(v) for v in result.values())
    if reference is not None:
        result['per_ID_KL']={k:dict(decisions=v['n'],BC=v['BC_sum']/v['n'],preproposal=v['step_sum']/v['n']) for k,v in sorted(per_id.items())}
        result['max_decision_latent_KL']=max_kl
    return result

def interpolate(q,before,proposal,factor):
    # named_parameters only: geometric buffers are never interpolated.
    with torch.no_grad():
        for name,w in q.named_parameters():
            w.copy_(proposal[name] if factor==1. else before[name]+factor*(proposal[name]-before[name]))

def transaction(q,ao,propose,evaluate,factors=FACTORS):
    before=copy.deepcopy(q.state_dict());opt=copy.deepcopy(ao.state_dict());buffers=Previous.fixed(q);trace=[]
    try:
        propose();proposal=copy.deepcopy(q.state_dict())
        assert Previous.fixed(q)==buffers
        for factor in factors:
            interpolate(q,before,proposal,factor);assert Previous.fixed(q)==buffers
            metrics,accepted=evaluate(factor);trace.append(dict(factor=factor,metrics=metrics,accepted=bool(accepted)))
            if accepted:return dict(accepted=True,factor=factor,candidates=trace,optimizer_moments='unscaled_single_proposal')
        q.load_state_dict(before);ao.load_state_dict(opt)
        assert digest(q.state_dict())==digest(before) and digest(ao.state_dict())==digest(opt)
        return dict(accepted=False,factor=None,candidates=trace,rollback_exact=True)
    except BaseException:
        q.load_state_dict(before);ao.load_state_dict(opt)
        assert digest(q.state_dict())==digest(before) and digest(ao.state_dict())==digest(opt)
        raise

def fit(obj,values,demos,p,guard,event,epochs=None):
    q,v,ao,vo=obj;buffers=Previous.fixed(q);frozen=Previous.dataset(obj,values,p)
    reference=locations(q,frozen,guard);trace=[];value_trace=[]
    for k in range(p['epochs'] if epochs is None else epochs):
        guard();ao.zero_grad(set_to_none=True)
        before=objective(q,frozen,demos,p,guard,backward=True)
        step_reference=locations(q,frozen,guard)
        norm=float(torch.nn.utils.clip_grad_norm_(q.parameters(),.5,error_if_nonfinite=True))
        assert all(w.grad is not None and torch.isfinite(w.grad).all() for w in q.parameters())
        def propose():
            guard();event('actor','BEFORE',k);ao.step();event('actor','AFTER',k)
        def evaluate(factor):
            metrics=objective(q,frozen,demos,p,guard,reference=reference,step_reference=step_reference)
            passed=metrics['combined_loss']<=before['combined_loss']-p['min_loss_decrease'] and all(max(m['BC'],m['preproposal'])<=p['max_per_ID_latent_KL'] for m in metrics['per_ID_KL'].values())
            return metrics,passed
        result=transaction(q,ao,propose,evaluate,p['backtrack_factors'])
        assert Previous.fixed(q)==buffers
        trace.append(dict(proposal=k,before=before,gradient_norm=norm,**result))
    f=torch.cat([g['features'] for g in frozen]);target=torch.cat([g['target'] for g in frozen])
    for k in range(p['epochs'] if epochs is None else epochs):
        guard();vo.zero_grad(set_to_none=True);loss=.5*(v(f)[:,0]-target).square().mean();loss.backward()
        norm=float(torch.nn.utils.clip_grad_norm_(v.parameters(),.5,error_if_nonfinite=True))
        guard();event('value','BEFORE',k);vo.step();event('value','AFTER',k)
        value_trace.append(dict(epoch=k,loss=float(loss.detach()),gradient_norm=norm))
    original_actor=read_state(p['bc_boundary_state'])['actor']
    identical=all(torch.equal(w,original_actor[name]) for name,w in q.state_dict().items())
    return dict(Actor_Adam=len(trace),Value_Adam=len(value_trace),accepted_Actor=sum(x['accepted'] for x in trace),
        trace=trace,value_trace=value_trace,actor_identical_BC=identical,full_current_owncarry_BPTT=True,
        fixed_buffers=buffers,checkpoint_selected='fixed_after_four_proposal_opportunities',
        old_control_training_audit='MISSING_UNCHANGED')
