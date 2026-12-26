"""Training-only T998 auxiliary scalar for an independently specified policy loss.

The caller supplies complete matched families and a standalone risk head. Only
the observation encoder and the recurrent state are shared with the Actor.
There is no optimizer, data loader, action selector or policy training loop.
"""
import json
import math
from numbers import Integral

import torch as T

from t987_joint_interface import make_head, prefix_hidden
from t998_memory import SIDES, _edge_loss


def auxiliary_loss(actor, risk_head, packets, actions, cost, *, families, conditions):
    """Return the ordered-history paired loss. Metadata is used only for validation.

    Each consecutive quartet must be SS, SF, FS, FF for a single unique layout.
    packets has shape [6,N,120 or 59] and includes the decision frame. actions
    is [N,2,2] in low/high drive order with fixed steering, cost is [N,2].
    The caller remains responsible for matching each recorded action and outcome
    to its audited prefix and for setting any policy-to-auxiliary loss weight.
    """
    if packets.ndim!=3 or packets.shape[0]!=6 or packets.shape[2] not in (59,120):
        raise ValueError("expected six temporal packets per start")
    n = packets.shape[1]
    if not n or n%4 or len(families)!=n or len(conditions)!=n:
        raise ValueError("every row must belong to a complete quartet")
    if actions.shape!=(n,2,2) or cost.shape!=(n,2):
        raise ValueError("two commands and two observed costs per start are required")
    seen=set()
    for start in range(0,n,4):
        group=tuple(families[start:start+4])
        if (any(not isinstance(f,Integral) or isinstance(f,bool) or f<0 for f in group)
                or len(set(group))!=1 or group[0] in seen or tuple(conditions[start:start+4])!=SIDES):
            raise ValueError("duplicated, mismatched or misordered family")
        seen.add(group[0])
    actor_storage={p.untyped_storage().data_ptr() for p in actor.parameters()}
    if any(p.untyped_storage().data_ptr() in actor_storage for p in risk_head.parameters()):
        raise ValueError("risk head must be independent of the deployed Actor")
    x,a,y=packets.detach(),actions.detach(),cost.detach()
    used=T.cat((x[:,:,:57],x[:,:,117:119]),dim=2) if x.size(2)==120 else x
    initial=used[0].reshape(-1,4,59)
    if not T.isfinite(used).all() or not (initial==initial[:,:1]).all():
        raise ValueError("invalid observations or mismatched initial packets")
    if not ((a.abs()<=1).all() and (a[:,0,0]<a[:,1,0]).all() and (a[:,0,1]==a[:,1,1]).all()):
        raise ValueError("drive interventions must preserve steering and command order")
    if not ((y>=0).all() and (y<=1).all()):
        raise ValueError("observed costs must lie in [0,1]")
    h=prefix_hidden(actor,x)
    before=prefix_hidden(actor,x[:-2])
    rate=(h-before)/.4
    drive,steer=a.to(h).chunk(2,-1)
    shared=h[:,None,:].expand(-1,2,-1)
    features=T.cat([shared,a.to(h),rate[:,None,:]*drive,shared*steer,
                    drive.square(),drive*steer,steer.square()],-1)
    err=risk_head(features).squeeze(-1)-y.to(h)
    return _edge_loss(T,err[:,0]-err[:,1])


def _scalar_reference(actor,head,raw,actions,cost):
    """Rebuild every prefix, action interaction and edge separately on CPU."""
    per_start=[]
    for k in range(raw.size(1)):
        h=None
        for i,packet in enumerate(raw.detach()[:,k]):
            row=T.cat([1.-packet[:48],packet[48:57],packet[117:119]])
            h=actor.memory(actor.encoder(row.unsqueeze(0)),h)
            if i==3: earlier=h[0]
        forecasts=[]
        for command in actions.detach()[k]:
            driver,steer=command.unbind()
            poly=T.stack([driver**2,driver*steer,steer**2])
            z=T.cat([h[0],command,2.5*(h[0]-earlier)*driver,h[0]*steer,poly])
            forecasts.append(head(z).reshape(()))
        low,high=cost.detach()[k].unbind()
        per_start.append((forecasts[0]-forecasts[1])-(low-high))
    terms=[]
    for i in range(0,len(per_start),4):
        for left,right in ((0,2),(1,3),(0,1),(2,3)):
            p,q=per_start[i+left],per_start[i+right]
            terms.append((p.square()+q.square())/8+(p-q).square()/16)
    return sum(terms)/len(terms)


def synthetic():
    """One CPU-only synthetic graph test, without an optimizer or saved weights."""
    import t965_policy as policy
    previous=(T.are_deterministic_algorithms_enabled(),
              T.is_deterministic_algorithms_warn_only_enabled(),T.get_num_threads())
    try:
        with T.random.fork_rng(devices=[]):
            actor=policy.make(T)
            return _test_cpu(policy,actor)
    finally:
        T.use_deterministic_algorithms(previous[0],warn_only=previous[1])
        T.set_num_threads(previous[2])


def _test_cpu(policy,actor):
    assert next(actor.parameters()).device.type=="cpu"
    head=make_head(actor)
    snapshot=policy.export(actor)
    initial_head=[p.detach().clone() for p in head.parameters()]
    rng=T.Generator(device="cpu").manual_seed(993)
    raw=T.rand((6,8,120),generator=rng,dtype=T.float64)
    raw[0]=raw[0,::4].repeat_interleave(4,dim=0)
    raw.requires_grad_()
    # Link both recorded commands and labels to command-head parameters.
    # Any omitted detach would expose a spurious policy gradient.
    commands=policy.forward(T,actor,raw)
    before=commands.detach().clone()
    offset=raw.new_tensor([[-.40,0.],[.40,0.]])
    actions=(commands[-1,:,None,:]+offset).tanh()
    cost=.8*T.rand((8,2),generator=rng,dtype=T.float64)+.1*commands[-1].sigmoid()
    metadata=dict(families=[3]*4+[11]*4,conditions=list(SIDES)*2)
    value=auxiliary_loss(actor,head,raw,actions,cost,**metadata)
    expected=_scalar_reference(actor,head,raw,actions,cost)
    T.testing.assert_close(value,expected,atol=1.e-13,rtol=0.)
    groups={name:list(module.parameters()) for name,module in
            (("encoder",actor.encoder),("memory",actor.memory),("commands",actor.head),
             ("auxiliary_head",head))}
    targets=[p for group in groups.values() for p in group]+[raw,actions,cost]
    def gradient(loss):
        return T.autograd.grad(loss,targets,allow_unused=True,retain_graph=True)
    actual,reference=gradient(value),gradient(expected)
    max_abs=0.
    for x,y in zip(actual,reference,strict=True):
        if x is None or y is None:
            assert x is y
        else:
            T.testing.assert_close(x,y,rtol=0.,atol=1.e-12)
            max_abs=max(max_abs,(x-y).abs().max().item())
    assert all(g is None for g in actual[-3:])
    at=0
    norms={}
    for name,params in groups.items():
        grads=actual[at:at+len(params)]
        at+=len(params)
        norms[name]=math.sqrt(sum(g.square().sum().item() for g in grads if g is not None))
        if name=="commands":
            assert all(g is None for g in grads)
        else:
            assert 0.<norms[name]<math.inf
    # A mock policy scalar permits a direct gradient-path test, with no update.
    mock=commands.square().mean()
    command_grads=T.autograd.grad(mock,groups["commands"],retain_graph=True)
    joint_grads=T.autograd.grad(mock+value,groups["commands"],retain_graph=True)
    assert all(T.equal(a,b) for a,b in zip(command_grads,joint_grads,strict=True))
    assert any(g.abs().max().item()>0 for g in command_grads)
    tie=T.full((4,),.25,dtype=T.float64,requires_grad=True)
    assert T.equal(T.autograd.grad(_edge_loss(T,tie),tie)[0],T.full_like(tie,.03125))
    arguments=dict(actor=actor,risk_head=head,packets=raw,actions=actions,cost=cost,**metadata)
    malformed=raw.detach().clone()
    malformed[0,1,0]+=.05
    steering=actions.detach().clone()
    steering[2,0,1]+=.05
    cases=dict(incomplete=dict(packets=raw[:,:7],actions=actions[:7],cost=cost[:7],
                               families=metadata["families"][:7],conditions=metadata["conditions"][:7]),
               mixed=dict(families=[3]*3+[11]*5),duplicate=dict(families=[3]*8),
               order=dict(conditions=["SS","FS","SF","FF"]+list(SIDES)),
               reset=dict(packets=malformed),steering=dict(actions=steering),
               reversed_drive=dict(actions=actions.flip(1)),attached_head=dict(risk_head=actor.head))
    for name,changes in cases.items():
        try:
            auxiliary_loss(**{**arguments,**changes})
        except ValueError:
            continue
        raise AssertionError("accepted invalid fixture "+name)
    assert all(p.grad is None for p in actor.parameters())
    assert all(T.equal(a,b) and a.grad is None for a,b in zip(head.parameters(),initial_head,strict=True))
    assert policy.export(actor)==snapshot
    assert T.equal(before,policy.forward(T,actor,raw.detach()).detach())
    return dict(synthetic_only=True,physical_steps=0,optimizer_steps=0,actor_updates=0,
                auxiliary_updates=0,layouts=2,starts=8,edges=8,loss=value.item(),
                scalar_abs=(value-expected).abs().item(),gradient_max_abs=max_abs,
                gradient_norms=norms,detached_inputs_actions_labels=True,
                command_gradient_unchanged=True,standalone_head=True,equal_residual_gradient=True,
                deployment_unchanged=True,rejected=list(cases))


if __name__=="__main__":
    assert __debug__
    print(json.dumps(synthetic(),allow_nan=False,sort_keys=True))
