"""Compare actual-command likelihoods on paired, fixed recurrent histories."""
from pathlib import Path
import fcntl
import os
import sys
import time
import traceback

import numpy as np
import archive_contract as P

sys.path.insert(0,str(P.HERE.parent/'t786_ppo_retention_baseline'))
import t786_learner as L

SIGMA = (.05,.05)
FLAGS = {'SAFE_GOAL':[0,1,0], 'COLLISION':[1,0,0], 'TIMEOUT':[0,0,1]}


def load(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def bitwise(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()


def score(trace, nominal, actors, end):
    a = load(P.ROOT/trace['original']['path'])
    assert len(a['states'])==trace['decisions'] and int(a['native_counts'].sum())==trace['physics']
    assert not a['ownership'].any() and a['stochastic'].all()
    assert not a['end_flags'][:-1].any() and a['end_flags'][-1].tolist()==FLAGS[trace['outcome']]
    for key in ('initial_native_integration','task_goal_xy','scene_sha256'):
        assert bitwise(a[key],nominal[key])
    assert bitwise(a['states'][0],nominal['states'][0])
    assert np.array_equal(a['native_counts'][:100],np.full(100,100))
    states, executed, raw, atoms = (a[k][:100] for k in ('states','actions','raw_actions','atom'))
    assert bitwise(states[1:,117:119],executed[:-1])
    assert bitwise(np.clip(raw,-1,1).astype('f4'),executed)
    edge = L.M.P.L.EDGE
    assert np.array_equal(atoms,np.where(raw>=edge,1,np.where(raw<=-edge,-1,0)))
    scores = []
    means = []
    with L.torch.no_grad():
        for model in actors:
            h = None
            loc = []
            for packet in states:
                assert time.time()<end
                norm = model.normalized(L.torch.from_numpy(packet[None]))
                encoded,h = model.core(model.encoder(norm)[None],h)
                loc.append(model.location(encoded[0],norm)[0])
            location = L.torch.stack(loc)
            means.append(location.numpy())
            scores.append(L.M.P.L.density(location,L.torch.from_numpy(raw),L.torch.from_numpy(atoms),SIGMA).numpy())
    assert bitwise(means[0],a['locations'][:100])
    assert np.max(np.abs(scores[0]-a['logp'][:100]))<=1e-9
    assert np.isfinite(scores).all()
    command_before,command_after = (np.clip(v,-1,1).astype('f4') for v in means)
    differences = command_after.astype('f8')-command_before
    per_step = scores[1]-scores[0]
    return dict(seed=trace['distinct_seed'],outcome=trace['outcome'],raw_sha256=trace['original']['sha256'],
                score=float(per_step.mean()),per_decision_log_ratio=per_step.tolist(),
                changed_mean_commands=sum(not bitwise(x,y) for x,y in zip(command_before,command_after)),
                max_executable_delta=np.max(np.abs(differences),axis=0).tolist())


def run(mode,end,spec):
    old, current = L.make_actor(), L.make_actor()
    expected = L.torch.load(P.ROOT/spec['candidate']['path'],map_location='cpu',weights_only=False)
    assert expected['base']==spec['base_actor']['sha256']
    L.set_adapters(current,expected['adapters'])
    assert current.phash()==expected['policy_hash']
    assert old.phash()=='9c379a6dd734c926e563a144dea3df475ece066aa6e115ae597e9636e419f1c0'
    assert all(not p.requires_grad for q in (old,current) for p in q.parameters())
    preflight = dict(state='PASS',source_records=8,decisions_per_record=100,physics=0,optimizer=0)
    if mode=='main':
        P.save(P.OUT/'PREFLIGHT.json',preflight)
    else:
        assert P.read(P.OUT/'PREFLIGHT.json')==preflight
    results = []
    for task in spec['tasks']:
        nominal = load(P.ROOT/task['nominal_reference']['path'])
        assert nominal['end_flags'][-1].tolist()==FLAGS['SAFE_GOAL']
        rows = [score(row,nominal,(old,current),end) for row in task['samples']]
        hit = [r for r in rows if r['outcome']=='SAFE_GOAL']
        miss = [r for r in rows if r['outcome']!='SAFE_GOAL']
        comparisons = [b['score']-a['score'] for a in hit for b in miss]
        passed = min(comparisons)>0 and all(r['changed_mean_commands'] for r in hit)
        results.append(dict(id=task['id'],traces=rows,failure_minus_success_pairwise=comparisons,
                            strict_gate=bool(passed)))
    first = next((r['id'] for r in results if r['strict_gate']),None)
    receipt = dict(tasks=results,priority_for_future_closed_loop=first,source_trajectories=8,
                   actor_forwards=1600,native=0,physics=0,optimizer=0,backward=0)
    if mode=='audit':
        assert receipt==P.read(P.OUT/'main.json')
    P.save(P.OUT/(mode+'.json'),receipt)


def entry():
    mode = sys.argv[1]
    assert __debug__ and mode in ('main','audit')
    assert P.UNITS[mode] in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    a = P.read(P.DOC/'AUTHORIZATION.json')
    end = float(os.environ['STAGE_NIGHT_ACTION_STOP'])
    assert time.time()<end<=a['learning_stop'] and a['units']==P.UNITS
    assert a['manifest_sha256']==P.MANIFEST_SHA and a['optimizer']==0
    assert P.UNITS[mode] in P.read(P.NIGHT/'REGISTERED_UNITS.json')['units']
    with (P.RUNS/'.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode=='main':
            P.OUT.mkdir()
        P.save(P.OUT/(mode+'_start.json'),dict(pid=os.getpid(),epoch=time.time(),end=end))
        try:
            def forbidden(*args,**kwargs):
                raise RuntimeError('Frozen compare forbids training')
            L.torch.Tensor.backward=L.torch.autograd.grad=L.torch.optim.Adam.step=forbidden
            run(mode,end,P.inputs())
        except BaseException:
            (P.OUT/(mode+'_failure.txt')).write_text(traceback.format_exc())
            raise


if __name__=='__main__':
    entry()
