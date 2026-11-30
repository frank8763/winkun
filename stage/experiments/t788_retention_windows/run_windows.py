"""Three deterministic causal continuations with a pre-integration command gate."""
from pathlib import Path
import fcntl
import io
import json
import os
import sys
import time
import traceback

import numpy as np
import window_contract as P

sys.path.insert(0, str(P.HERE.parent / 't786_ppo_retention_baseline'))
import t786_contract as C
import t786_native as Native


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return (a.shape, a.dtype, a.tobytes()) == (b.shape, b.dtype, b.tobytes())


def in_window(i, windows):
    return any(lo <= i < hi for lo, hi in windows)


def old_record(row, old):
    a = load(P.checked(row['reference']))
    assert not a['ownership'].any() and not a['stochastic'].any()
    return dict(task=np.array(P.TASK), seed=np.int64(-1), policy=np.array(old.phash()),
                states=a['states'], raw=a['raw_actions'], location=a['locations'], actions=a['actions'],
                flags=a['end_flags'], counts=a['native_counts'], poses=a['poses'], last_pose=a['next_poses'][-1],
                hold_sha256=a['hold_sha256'], initial=a['initial_native_integration'],
                final=a['final_native_integration'], goal=a['task_goal_xy'],
                scene=np.array(bytes(a['scene_sha256']).hex()),
                max_abs_xy=np.maximum(np.abs(a['poses'][:,:2]).max(1),np.abs(a['next_poses'][:,:2]).max(1)))


def verify_prefix(a, reference, stop):
    n = min(stop, len(a['states']), len(reference['states']))
    for key in ('states','actions','counts','poses','flags','hold_sha256'):
        assert same(a[key][:n], reference[key][:n]), (key, stop)
    if n < stop:
        assert n == len(a['states']) == len(reference['states'])
        assert same(a['final'], reference['final'])
    if n == stop and len(a['states']) > stop and len(reference['states']) > stop:
        assert same(a['states'][stop], reference['states'][stop])
    assert same(a['initial'], reference['initial'])


def verify_record(arm, a, old, current, row, base, earlier, learner):
    explicit = []
    windows = P.SCHEDULE[arm]
    n = len(a['states'])
    assert n <= 234 and a['states'].shape == (n,120)
    assert a['policy'].item() == current.phash() and a['teacher'].item() == old.phash()
    assert a['states'].dtype == np.float32 and a['actions'].dtype == np.float32
    expected = row['job']['initial_contract']
    assert C.hash_bytes(a['states'][0].tobytes()) == expected['initial120_sha256']
    assert C.hash_bytes(a['initial'].tobytes()) == expected['integration_sha256']
    assert a['scene'].item() == expected['scene_sha256'] and np.array_equal(a['goal'], expected['goal_xy'])
    assert same(a['states'][1:,117:119], a['actions'][:-1])
    pose = a['last_pose']
    assert np.isfinite(a['poses']).all() and np.isfinite(pose).all()
    assert np.isfinite(a['final']).all() and a['final'].shape == a['initial'].shape
    assert a['counts'].min() > 0 and a['counts'].max() <= 100
    steps = int(a['counts'].sum())
    assert steps <= 23334 and not a['flags'][:-1].any() and a['flags'][-1].sum() == 1
    assert a['hold_sha256'].shape == (n,32)
    start = windows[0][0]
    verify_prefix(a,base,start)
    if arm == '11':
        verify_prefix(a,earlier,123)
    with learner.torch.no_grad():
        h_old = h_now = None
        for i,x in enumerate(a['states']):
            tensor = learner.torch.from_numpy(x[None])
            proposals = []
            new_carries = []
            for q,h in ((current,h_now),(old,h_old)):
                assert not q.sample
                command, _, carry, _ = q.step(tensor,h)
                proposals.append(command[0].numpy())
                new_carries.append(carry)
            h_now, h_old = new_carries
            now, teacher = proposals
            active = in_window(i,windows)
            assert same(a['current_actions'][i],now) and same(a['old_actions'][i],teacher)
            assert same(a['current_carry'][i],h_now[0,0].numpy()) and same(a['old_carry'][i],h_old[0,0].numpy())
            assert bool(a['substitution'][i]) == active and same(a['actions'][i], teacher if active else now)
            explicit.append(active and not same(now,teacher))
    collision, goal, timeout = map(bool,a['flags'][-1])
    evidence = [dict(start=lo,end=hi,decisions=max(0,min(hi,n)-lo),
                     changed=sum(explicit[lo:hi]),qualified=any(explicit[lo:hi]))
                for lo,hi in windows]
    return dict(arm=arm,baseline_prefix_decisions=min(start,n),early_pair_prefix_decisions=min(123,n) if arm=='11' else None,
                windows=evidence,physics=steps,goal=goal,collision=collision,timeout=timeout,
                remaining_m=float(np.linalg.norm(pose[:2]-a['goal'])),
                safe_goal=goal and not collision,
                qualified_all_windows=all(v['qualified'] for v in evidence))


def collect(arm, weights, old, base, earlier, learner, end):
    w = Native.worker
    q = w['actor']
    learner.set_adapters(q,weights)
    q.sample = old.sample = False
    q.rng = old.rng = None
    old.reset_noise()
    step = q.step
    windows = P.SCHEDULE[arm]
    w['module'].ACTIVE = dict(w['original'])
    contract = w['contract']['tasks'][P.TASK]['job']
    w['module'].ACTIVE['circle_shift_x_m'] = contract.get('circle_shift_x_m',w['original']['circle_shift_x_m'])
    can = dict(session=None,holds=0,old_carry=None)
    trace = {k:[] for k in ('current_actions','old_actions','current_carry','old_carry','substitution')}
    gates = []

    def guard(physical=False):
        if time.time() >= end:
            raise TimeoutError('T788 main deadline')

    def charge():
        can['holds'] += 1
        assert can['holds'] <= 23334

    def switched(x, hidden):
        session = can['session']
        i = len(session.rows)
        now, loc, next_carry, extra = step(x,hidden)
        t501, _, can['old_carry'], _ = old.step(x,can['old_carry'])
        active = in_window(i,windows)
        for key,value in (('current_actions',now[0].numpy()),('old_actions',t501[0].numpy()),
                          ('current_carry',next_carry[0,0].numpy()),('old_carry',can['old_carry'][0,0].numpy()),
                          ('substitution',active)):
            trace[key].append(value)
        if any(i == lo for lo,_ in windows):
            gates.append(dict(window=i, step=session.steps, prefix='PASS',
                              t786=now[0].tolist(),t501=t501[0].tolist(),
                              changed=not same(now,t501)))
            # This body executes before Session makes its first native call for the hold.
            with (P.OUT/'BRANCH_GATES.jsonl').open('a') as file:
                file.write(json.dumps(dict(arm=arm,**gates[-1]))+'\n')
            assert gates[-1]['changed'], (arm,i,'first executed command did not change')
        return (t501 if active else now), loc, next_carry, extra

    session = None
    q.step = switched
    try:
        session = w['owner'].Session(contract,w['native'],w['create'],w['wrapper'],guard,charge,q)
        can['session'] = session
        lead = windows[0][0]
        while not session.done():
            i = len(session.rows)
            comparisons = [(base,lead)] + ([(earlier,123)] if arm=='11' else [])
            for ref,cut in comparisons:
                if i <= cut:
                    assert session.steps == int(ref['counts'][:i].sum())
                    assert same(session.packet(),ref['states'][i]), (arm,i,'observation')
                    if i:
                        assert same(session.digests[-1],ref['hold_sha256'][i-1])
                        assert same(session.previous,ref['actions'][i-1])
            _,hd = session.step(owner=int(in_window(i,windows)))
            for ref,cut in comparisons:
                if i < cut:
                    assert same(hd,ref['hold_sha256'][i]), (arm,i,'hold digest')
        a = session.arrays()
        assert session.steps == can['holds'] == int(a['native_counts'].sum())
        assert session.result()['complete']
        outcome = dict(task=np.array(P.TASK),policy=np.array(q.phash()),teacher=np.array(old.phash()),
                       states=a['states'],actions=a['actions'],flags=a['end_flags'],counts=a['native_counts'],
                       poses=a['poses'],last_pose=a['next_poses'][-1],
                       initial=session.initial,final=a['final_native_integration'],goal=session.goal,
                       scene=np.array(session.scene),hold_sha256=np.asarray(session.digests),
                       **{k:np.asarray(v) for k,v in trace.items()})
        b = io.BytesIO()
        np.savez(b,**outcome)
        assert b.tell() <= P.SLOT
        with (P.OUT/f'arm_{arm}.npz').open('xb') as file:
            file.write(b.getbuffer())
        return outcome
    except BaseException:
        if session is not None:
            np.savez(P.OUT/f'partial_{arm}.npz', states=np.asarray([r[0] for r in session.rows]),
                     actions=np.asarray([r[1] for r in session.rows]),holds=np.asarray(session.digests),
                     steps=np.int64(session.steps),packet=session.packet(),
                     integration=w['owner'].E.N.K.R.integration(session.env))
        raise
    finally:
        q.step = step
        if session is not None:
            session.close()


def run(mode,end):
    import t786_learner as L

    panel,row,control = P.inputs()
    baseline = load(P.RUNS/'t787_old_retention'/control['record'])
    job = dict(row['job'],exact_snapshot=str(P.checked(row['reset_snapshot'])))
    contract = {'tasks':{P.TASK:{'job':job}}}
    old = L.make_actor()
    current = L.make_actor()
    ckpt = L.torch.load(P.checked(panel['candidate']),map_location='cpu',weights_only=False)
    assert ckpt['base'] == panel['base_actor']['sha256']
    weights = ckpt['adapters']
    L.set_adapters(current,weights)
    assert current.phash() == ckpt['policy_hash']
    old.sample = current.sample = False
    assert L.verify(old,old_record(row,old),P.TASK,None,contract)['safe']
    assert L.verify(current,baseline,P.TASK,None,contract)['collision']
    C.DOC = C.OUT = P.OUT
    C.requests = lambda: [(P.TASK,None)]
    if mode=='main':
        profile = io.BytesIO()
        np.savez(profile, task=np.array(P.TASK), policy=np.array(current.phash()), teacher=np.array(old.phash()),
                 states=np.zeros((234,120),'f4'), actions=np.zeros((234,2),'f4'), flags=np.zeros((234,3),'u1'),
                 counts=np.zeros(234,'u1'), poses=np.zeros((234,3),'f8'), last_pose=np.zeros(3,'f8'),
                 initial=np.zeros(203,'f8'), final=np.zeros(203,'f8'), goal=np.zeros(2,'f8'), scene=baseline['scene'],
                 hold_sha256=np.zeros((234,32),'u1'), current_actions=np.zeros((234,2),'f4'),
                 old_actions=np.zeros((234,2),'f4'), current_carry=np.zeros((234,64),'f8'),
                 old_carry=np.zeros((234,64),'f8'), substitution=np.zeros(234,'?'))
        assert profile.tell() <= P.SLOT
        P.save(P.OUT/'INPUT_CONTRACT.json',contract)
        Native.start(0,end)
        try:
            assert Native.collect(0,weights,True)=='ZERO_STEP_PASS'
            assert time.time()<end-90
            P.save(P.OUT/'PREFLIGHT.json',dict(state='PASS',physics=0,raw_controls=3,
                   actual_reset=row['job']['initial_contract'],cap=23334,candidate=panel['candidate'],
                   max_uncompressed_record_bytes=profile.tell()))
            earlier = None
            for arm in P.SCHEDULE:
                result = collect(arm,weights,old,baseline,earlier,L,end)
                if arm=='10':
                    earlier = result
        finally:
            assert Native.close()==os.getpid()
    else:
        assert P.read(P.OUT/'PREFLIGHT.json')['state']=='PASS'
        assert P.read(P.OUT/'INPUT_CONTRACT.json')==contract
    earlier = load(P.OUT/'arm_10.npz')
    results = []
    observed = [json.loads(line) for line in (P.OUT/'BRANCH_GATES.jsonl').read_text().splitlines()]
    expected = []
    old.reset_noise()
    current.reset_noise()
    for arm in P.SCHEDULE:
        path = P.OUT/f'arm_{arm}.npz'
        a = load(path)
        for lo,_ in P.SCHEDULE[arm]:
            if lo<len(a['states']):
                now,teacher = a['current_actions'][lo],a['old_actions'][lo]
                expected.append(dict(arm=arm,window=lo,step=int(a['counts'][:lo].sum()),prefix='PASS',
                                     t786=now.tolist(),t501=teacher.tolist(),changed=not same(now,teacher)))
        outcome = verify_record(arm,a,old,current,row,baseline,earlier,L)
        outcome['sha256'] = P.sha(path.read_bytes())
        results.append(outcome)
    assert observed == expected and all(x['changed'] for x in observed)
    physics = sum(x['physics'] for x in results)
    assert physics <= 70002 and len(results)==3
    result = dict(arms=results,gates=observed,physics=physics,native=3,
                  commands=6,optimizer=0,backward=0,independent_audit_physics=0,
                  exclusively_diagnostic=True)
    if mode=='audit':
        assert P.read(P.OUT/'main.json')==result
    P.save(P.OUT/(mode+'.json'),result)


def main():
    mode = sys.argv[1]
    assert __debug__ and mode in ('main','audit')
    auth = P.read(P.DOC/'AUTHORIZATION.json')
    assert auth['units']==P.UNITS and auth['optimizer']==0
    assert P.UNITS[mode] in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    end = float(os.environ['STAGE_NIGHT_ACTION_STOP'])
    assert time.time()<end<=auth['absolute_end']
    with (P.RUNS/'.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode=='main':
            P.OUT.mkdir()
        P.save(P.OUT/(mode+'_start.json'),dict(pid=os.getpid(),epoch=time.time(),end=end))
        try:
            run(mode,end)
        except BaseException:
            (P.OUT/(mode+'_failure.txt')).write_text(traceback.format_exc())
            raise


if __name__=='__main__':
    main()
