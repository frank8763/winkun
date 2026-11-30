"""Baseline A. All stochastic likelihoods are for the latent draw before saturation."""
import math
import os
import sys
import numpy as np
import t786_contract as C

# Historical imports remap affinity to Stage 14/15. Both belong to the service slice.
sys.path.insert(0, str(C.ROOT/'stage/experiments/t665_remaining_verification'))
import t665_learning as M

torch = M.torch
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def make_actor():
    p = C.read(C.BASE)
    assert C.file_sha(p['initial']['path']) == C.LOCK and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    q = M.L.frozen(p, p['initial']['path'])
    q.p = dict(q.p, raw_sigma=[.05, .05])
    return q


def adapters(q):
    return {k: v.detach().clone() for k, v in q.state_dict().items()
            if k.startswith(('drive_adapter.', 'steer_adapter.'))}


def set_adapters(q, state):
    assert state.keys() == adapters(q).keys()
    q.drive_adapter.load_state_dict({k.split('.',1)[1]: v for k,v in state.items() if k.startswith('drive_')})
    q.steer_adapter.load_state_dict({k.split('.',1)[1]: v for k,v in state.items() if k.startswith('steer_')})


def make():
    p = C.read(C.BASE)
    q = make_actor()
    q.drive_adapter.requires_grad_(True)
    q.steer_adapter.requires_grad_(True)
    variables = M.L.variables(q)
    assert sum(v.numel() for v in variables) == 11906
    v = M.Value(p['baseline_seed'])
    return (q, v, torch.optim.Adam(variables, lr=3e-5, foreach=False, fused=False),
            torch.optim.Adam(v.parameters(), lr=3e-4, foreach=False, fused=False))


def checkpoint(obj):
    q, v, ao, vo = obj
    return dict(base=C.LOCK, adapters=adapters(q), value=v.state_dict(), actor_opt=ao.state_dict(),
                value_opt=vo.state_dict(), policy_hash=q.phash())


def density(loc, raw):
    return (-.5*((raw-loc)/.05).square()-math.log(.05*math.sqrt(2*math.pi))).sum(-1)


def verify(q, a, name, seed, contract):
    entry = contract['tasks'][name]
    x, action, raw, loc = (a[k] for k in ('states','actions','raw','location'))
    flags, counts = a['flags'], a['counts']
    assert x.dtype == np.float32 and x.shape == (len(counts),120) and len(x) <= 642
    assert a['policy'].item() == q.phash() and a['task'].item() == name
    assert a['seed'].item() == (-1 if seed is None else seed)
    assert np.array_equal(x[1:,117:119], action[:-1]) and not x[0,117:119].any()
    assert counts.min()>0 and counts.max()<=100 and counts.sum()<=entry['job']['case']['step_cap']
    assert not flags[:-1].any() and flags[-1].sum()==1
    reset=entry['job']['initial_contract']
    assert C.hash_bytes(x[0].tobytes())==reset['initial120_sha256']
    assert C.hash_bytes(a['initial'].tobytes())==reset['integration_sha256']
    assert a['scene'].item()==reset['scene_sha256'] and np.array_equal(a['goal'], reset['goal_xy'])
    assert np.isfinite(a['max_abs_xy']).all() and np.isfinite(raw).all()
    noise = np.random.default_rng(seed).normal(size=raw.shape) if seed is not None else np.zeros_like(raw)
    assert np.array_equal(raw, loc + .05*noise)
    assert action.dtype==np.float32 and np.array_equal(action, raw.clip(-1,1).astype('f4'))
    assert a['hold_sha256'].shape==(len(x),32) and a['final'].shape==a['initial'].shape
    with torch.no_grad():
        # Independent single-decision reconstruction includes the deployment carry.
        h = None
        for observation, mu in zip(torch.from_numpy(x), loc):
            n=q.normalized(observation[None])
            encoded,h=q.core(q.encoder(n)[None],h)
            assert np.array_equal(q.location(encoded[0],n)[0].numpy(),mu)
    collision, goal, timeout = map(bool,flags[-1])
    boundary = bool(a['max_abs_xy'].max()>7.)
    return dict(safe=goal and not collision and not boundary, collision=collision,
                boundary=boundary, timeout=timeout, physics=int(counts.sum()))


def update(obj, rows, outcomes, record_step):
    q,v,ao,vo = obj
    groups = []
    fixed=M.L.fixed_hash(q)
    for a,r in zip(rows,outcomes,strict=True):
        g=M.features(q,dict(states=a['states'],actions=a['actions']),str(a['task']),None)
        with torch.no_grad():
            raw=torch.from_numpy(a['raw'])
            old=density(torch.from_numpy(a['location']),raw)
            target=torch.full_like(old,float(r['safe'])-float(r['collision']))
            advantage=target-v(g['f'])
        groups.append((g,raw,old,target,advantage))
    assert len(groups)==4
    for k in range(4):
        ao.zero_grad(set_to_none=True)
        terms=[]
        for g,raw,old,target,advantage in groups:
            ratio=(density(M.location(q,g),raw)-old).exp()
            if k==0:
                assert float((ratio.detach()-1).abs().max())<1e-10
            terms.append(torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).sum()/512)
        loss=-torch.stack(terms).mean()
        record_step('actor',k,'before')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(M.L.variables(q),1.,error_if_nonfinite=True)
        ao.step()
        record_step('actor',k,'after')
    for k in range(16):
        vo.zero_grad(set_to_none=True)
        loss=torch.stack([(v(g['f'])-target).square().mean() for g,_,_,target,_ in groups]).mean()
        record_step('value',k,'before')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(v.parameters(),1.,error_if_nonfinite=True)
        vo.step()
        record_step('value',k,'after')
    assert M.L.fixed_hash(q)==fixed
    assert all(torch.isfinite(t).all() for t in [*q.parameters(),*v.parameters()])
