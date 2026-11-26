"""Matched 128-step BC continuation versus verified recovery augmentation.

Data intervention only. Every ID owns two equally weighted trajectory slots.
Only teacher-owned suffix decisions are labels; GRU BPTT retains real prefixes.
No PPO, Value, raw-action likelihood, teacher hidden transplant or runtime switch.
"""
from pathlib import Path
import copy,sys,gzip,io
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'stage/experiments/t735_plastic_acquisition'))
import t735_learning as Base
torch,np,digest=Base.torch,Base.np,Base.digest

def make(p):
    q=Base.A.frozen(p,p['bc_model']['path']);q.requires_grad_(True)
    assert q.phash()==p['bc_model']['policy_hash']
    assert sum(w.numel() for w in q.parameters())==87780
    ao=torch.optim.Adam(q.parameters(),lr=.0003,foreach=False,fused=False)
    assert not ao.state
    return q,ao

def state(obj):return copy.deepcopy(dict(actor=obj[0].state_dict(),actor_opt=obj[1].state_dict()))
def load(obj,s):obj[0].load_state_dict(copy.deepcopy(s['actor']));obj[1].load_state_dict(copy.deepcopy(s['actor_opt']))
def slots(p,nominal,recovery,qualified,arm):
    assert arm in ['nominal_control','qualified_augmentation']
    result=[];ids=list(p['training_ids']);assert len(ids)==len(set(ids))==12
    for jid in ids:
        original=nominal[jid];assert original['id']==jid and original['first']==0
        result.append(dict(original,slot=0,origin='original_nominal'))
        if arm=='qualified_augmentation' and jid in qualified:
            corrected=recovery[jid];assert corrected['id']==jid and 0<corrected['first']<len(corrected['x'])
            result.append(dict(corrected,slot=1,origin='verified_safe_recovery_suffix'))
        else:result.append(dict(original,slot=1,origin='nominal_fallback_or_control'))
    assert len(result)==24 and all(sum(x['id']==jid for x in result)==2 for jid in ids)
    return result

def objective(q,data,guard,backward=False):
    assert len(data)==24;total=0.
    with torch.set_grad_enabled(backward):
        for g in data:
            guard();first=g['first'];assert 0<=first<len(g['x'])
            mu,_=Base.sequence(q,g['x']);loss=Base.action_loss(mu[first:],g['y'][first:]).mean()/24
            assert torch.isfinite(loss)
            if backward:loss.backward()
            total+=float(loss.detach())
    return total

def fit(obj,data,p,guard,event,steps=None):
    q,ao=obj;fixed=Base.fixed(q);trace=[]
    for k in range(p['bc_continuation_steps'] if steps is None else steps):
        guard();ao.zero_grad(set_to_none=True);loss=objective(q,data,guard,backward=True)
        norm=float(torch.nn.utils.clip_grad_norm_(q.parameters(),.5,error_if_nonfinite=True))
        assert all(w.grad is not None and torch.isfinite(w.grad).all() for w in q.parameters())
        guard();event('actor','BEFORE',k);ao.step();event('actor','AFTER',k)
        assert Base.fixed(q)==fixed and all(torch.isfinite(w).all() for w in q.parameters())
        trace.append(dict(step=k,loss_before=loss,gradient_norm=norm))
    return dict(Actor_Adam=len(trace),Value_Adam=0,trace=trace,full_current_owncarry_BPTT=True,prefix_labels_excluded=True,
        prefix_BPTT_retained=True,loss='equal_ID_two_trajectory_slots_executed_action_BC',fixed_buffers=fixed,
        final_checkpoint='fixed_last_128_step',optimizer='fresh_Adam_same_for_both_arms',new_RL=False)

export=Base.export
write_state=Base.write_state
read_state=Base.read_state
