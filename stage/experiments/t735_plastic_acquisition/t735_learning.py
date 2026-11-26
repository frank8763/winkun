"""B0-initialized, fixed-size, full recurrent plasticity acquisition pilot.

Full-history gradients, checkpointed original readout arithmetic; no old loss.
This is demonstration-assisted engineering PPO, not DAPG reproduction.
"""
from pathlib import Path
import copy, gzip, io, sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'stage/experiments/t703_projected_local'))
import t703_actor as A
sys.path.insert(0,str(ROOT/'stage/experiments/t699_matched_value'))
import t699_actor as B
sys.path.insert(0,str(ROOT/'stage/experiments/t441_joint_actor_critic'))
import t441_learning as Density
from torch.utils.checkpoint import checkpoint as recompute
import sparse_basis as Sparse
torch,np,digest=A.torch,A.np,A.digest

def readout(q,h,n):
    # Only the learning forward/backward uses exact support pruning. Historical
    # model loaders, native workers and full-history inspectors keep their
    # original inference arithmetic. This process has one synchronous learner.
    original=B.Parent.basis
    B.Parent.basis=Sparse.basis
    try:return q.location(h,n)
    finally:B.Parent.basis=original

def fixed(q):
    return digest(dict(q.named_buffers()))

def make(p):
    q=A.frozen(p,p['learner_initial']['path'])
    q.requires_grad_(True)
    assert sum(v.numel() for v in q.parameters())==87780
    assert set(dict(q.named_buffers()))=={'mean','scale','compat_centers','compat_radii'}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(p['seed'])
        v=torch.nn.Sequential(torch.nn.Linear(184,64),torch.nn.Tanh(),torch.nn.Linear(64,1)).double()
        torch.nn.init.zeros_(v[-1].weight);torch.nn.init.zeros_(v[-1].bias)
    ao=torch.optim.Adam(q.parameters(),lr=p['actor_lr'],foreach=False,fused=False)
    vo=torch.optim.Adam(v.parameters(),lr=p['value_lr'],foreach=False,fused=False)
    return q,v,ao,vo

def state(obj):
    return copy.deepcopy({k:v.state_dict() for k,v in zip(['actor','value','actor_opt','value_opt'],obj)})

def load(obj,s):
    for k,v in zip(['actor','value','actor_opt','value_opt'],obj):
        v.load_state_dict(copy.deepcopy(s[k]))

def sequence(q,x,checkpointed=True):
    assert x.ndim==2 and x.shape[1]==120 and len(x)>0
    n=q.normalized(x)
    h,_=q.core(q.encoder(n)[:,None])
    h=h[:,0]
    values=[]
    for off in range(0,len(x),32):
        hh,nn=h[off:off+32],n[off:off+32]
        if checkpointed and torch.is_grad_enabled():
            values.append(recompute(lambda h,n:readout(q,h,n),hh,nn,use_reentrant=False,preserve_rng_state=False))
        else:
            values.append(readout(q,hh,nn))
    return torch.cat(values),torch.cat([h,n],-1)

def action_loss(loc,target):
    # Threshold1 is deliberately the prior t446 conservative boundary hinge,
    # not the float32 rounding midpoint used for coarsened density tails.
    return torch.where(target>=1,torch.relu(1-loc).square(),
        torch.where(target<=-1,torch.relu(1+loc).square(),(loc-target).square()))

def demo_loss(q,demos,guard,backward,weight):
    value=0.
    for g in demos:
        guard()
        loc,_=sequence(q,g['x'])
        term=weight*action_loss(loc,g['y']).mean()/len(demos)
        if backward:term.backward()
        value+=float(term.detach())
    return value

def bc(obj,demos,p,guard,event,steps=None):
    q,v,ao,vo=obj;buffers=fixed(q);trace=[]
    for k in range(p['bc_steps'] if steps is None else steps):
        guard();ao.zero_grad(set_to_none=True)
        loss=demo_loss(q,demos,guard,True,1.)
        norm=float(torch.nn.utils.clip_grad_norm_(q.parameters(),.5,error_if_nonfinite=True))
        assert all(w.grad is not None and torch.isfinite(w.grad).all() for w in q.parameters())
        guard();event('actor','BEFORE',k);ao.step();event('actor','AFTER',k)
        assert fixed(q)==buffers
        trace.append(dict(step=k,loss=loss,gradient_norm=norm))
    return dict(Actor_Adam=len(trace),Value_Adam=0,trace=trace)

def returns(reward,discount):
    result=torch.zeros_like(reward);last=reward.new_zeros(())
    for i in range(len(reward)-1,-1,-1):
        last=reward[i]+discount[i]*last;result[i]=last
    return result

def dataset(obj,values,p,require_owncarry=True):
    q,v,*_=obj;data=[]
    with torch.no_grad():
        for a,r in values:
            first=int(a.get('recovery_first',0));x=torch.tensor(a['states'],dtype=torch.float64)
            assert r['complete'] and not r['administrative_censor']
            assert not a['end_flags'][:-1].any() and a['end_flags'][-1].sum()==1
            assert not a['ownership'][first:].any() and a['stochastic'][first:].all()
            loc,f=sequence(q,x)
            assert float((loc-torch.tensor(a['locations'])).abs().max())<1e-10
            if require_owncarry:
                recorded=np.vstack([a['hidden_before'][1:],a['last_hidden_after'][None]])
                assert float((f[:,:64]-torch.tensor(recorded)).abs().max())<1e-10
            raw=torch.tensor(a['raw_actions']);atom=torch.tensor(a['atom']);old=torch.tensor(a['logp'])
            error=float((Density.density(loc[first:],raw[first:],atom[first:],p['raw_sigma'])-old[first:]).abs().max())
            assert error<1e-8,error
            rw=torch.tensor(a['rewards'],dtype=torch.float64)[first:]
            discount=torch.tensor(p['gamma_native']**a['native_counts'][first:],dtype=torch.float64)
            discount[-1]=0.
            target=returns(rw,discount)
            feature=f[first:].detach();adv=target-v(feature)[:,0]
            data.append(dict(x=x,first=first,raw=raw[first:],atom=atom[first:],old=old[first:],
                features=feature,target=target,adv=adv,id=r['job_id']))
    adv=torch.cat([g['adv'] for g in data]);mean=adv.mean();sd=adv.std(unbiased=False).clamp_min(1e-8)
    for g in data:g['adv']=(g['adv']-mean)/sd
    return data

def fit(obj,values,demos,p,guard,event,rnd,epochs=None):
    q,v,ao,vo=obj;buffers=fixed(q);data=dataset(obj,values,p)
    count=sum(len(g['adv']) for g in data);trace=[];value_trace=[]
    demo_weight=p['demo_lambda0']*p['demo_decay']**rnd
    for k in range(p['epochs'] if epochs is None else epochs):
        guard();ao.zero_grad(set_to_none=True);total=0.
        for g in data:
            guard();loc,_=sequence(q,g['x']);loc=loc[g['first']:]
            delta=Density.density(loc,g['raw'],g['atom'],p['raw_sigma'])-g['old']
            ratio=delta.exp();assert torch.isfinite(ratio).all()
            loss=-torch.minimum(ratio*g['adv'],ratio.clamp(1-p['clip'],1+p['clip'])*g['adv']).sum()/count
            loss.backward();total+=float(loss.detach())
        demo=demo_loss(q,demos,guard,True,demo_weight)
        norm=float(torch.nn.utils.clip_grad_norm_(q.parameters(),.5,error_if_nonfinite=True))
        assert all(w.grad is not None and torch.isfinite(w.grad).all() for w in q.parameters())
        guard();event('actor','BEFORE',k);ao.step();event('actor','AFTER',k)
        assert fixed(q)==buffers and all(torch.isfinite(w).all() for w in q.parameters())
        trace.append(dict(epoch=k,policy_loss=total,demo_executed_command_loss=demo,
            demo_weight=demo_weight,gradient_norm=norm))
    # Separate training-only Value uses detached pre-update own-carry features.
    f=torch.cat([g['features'] for g in data]);target=torch.cat([g['target'] for g in data])
    for k in range(p['epochs'] if epochs is None else epochs):
        guard();vo.zero_grad(set_to_none=True)
        loss=.5*(v(f)[:,0]-target).square().mean();loss.backward()
        norm=float(torch.nn.utils.clip_grad_norm_(v.parameters(),.5,error_if_nonfinite=True))
        guard();event('value','BEFORE',k);vo.step();event('value','AFTER',k)
        value_trace.append(dict(epoch=k,loss=float(loss.detach()),gradient_norm=norm))
    return dict(Actor_Adam=len(trace),Value_Adam=len(value_trace),trace=trace,value_trace=value_trace,
        full_current_owncarry_BPTT=True,training_only_value_features='detached_preupdate',
        old_task_loss=False,decisions=count,prefix_scores_excluded=True,prefix_BPTT_retained=True,
        raw_environment_reward_unchanged=True,fixed_buffers=buffers)

def export(q,p,path,new_RL=True):
    joint=dict(actor=copy.deepcopy(q.state_dict()));b=io.BytesIO()
    torch.save(dict(joint_state=joint,architecture=B.ARCH,policy_hash=q.phash(),joint_hash=digest(joint),
        new_RL=new_RL,optimizer_separate=True,runtime_teacher=False,train_GRU=True),b)
    blob=gzip.compress(b.getvalue(),mtime=0);assert len(blob)<3*2**20
    with Path(path).open('xb') as f:f.write(blob)
    return dict(path=str(path),sha256=B.sha(path),bytes=len(blob),policy_hash=q.phash(),joint_hash=digest(joint))

def write_state(path,s):
    b=io.BytesIO();torch.save(s,b);blob=gzip.compress(b.getvalue(),mtime=0);assert len(blob)<6*2**20
    with Path(path).open('xb') as f:f.write(blob)
    return dict(path=str(path),sha256=B.sha(path),state_hash=digest(s))

def read_state(row):
    assert B.sha(row['path'])==row['sha256']
    s=torch.load(io.BytesIO(gzip.decompress(Path(row['path']).read_bytes())),map_location='cpu',weights_only=True)
    assert digest(s)==row['state_hash'];return s
