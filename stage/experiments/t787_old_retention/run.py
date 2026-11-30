"""Freeze the audited checkpoint; run original starts, then repeat only the first loss."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import fcntl
import multiprocessing
import os
import sys
import time
import traceback

import numpy as np
import panel as P

sys.path.insert(0, str(P.HERE.parent / 't786_ppo_retention_baseline'))
import t786_contract as C
import t786_native as Native


def worker_start(index, end, panel):
    C.OUT = C.DOC = P.OUT
    C.requests = lambda: [(r['id'], None) for r in panel['rows']]
    return Native.start(index, end)


def worker_run(slot, weights, cancel=False, repeat_index=None):
    if repeat_index is not None:
        schedule = C.requests()
        C.requests = lambda: [*schedule, schedule[repeat_index]]
    return Native.collect(slot, weights, cancel)


def archive(row, base, contract, learner):
    with np.load(P.ROOT / row['reference']['path'], allow_pickle=False) as a:
        physical = a['native_counts']
        decisions = np.maximum(np.abs(a['poses'][:, :2]).max(1), np.abs(a['next_poses'][:, :2]).max(1))
        assert not a['ownership'].any() and not a['stochastic'].any()
        assert a['end_flags'][-1].tolist() == [0, 1, 0]
        data = dict(task=np.array(row['id']), seed=np.int64(-1), policy=np.array(base.phash()),
                    states=a['states'], raw=a['raw_actions'], location=a['locations'], actions=a['actions'],
                    flags=a['end_flags'], counts=physical, poses=a['poses'], last_pose=a['next_poses'][-1],
                    hold_sha256=a['hold_sha256'], initial=a['initial_native_integration'],
                    final=a['final_native_integration'], goal=a['task_goal_xy'],
                    scene=np.array(bytes(a['scene_sha256']).hex()), max_abs_xy=decisions)
    result = score(row, base, data, contract, learner)
    assert result['safe'] and result['physics'] == row['baseline_physics']
    assert result['decision_max_abs_xy'] == row['baseline_decision_max_abs_xy']
    return result


def score(row, q, a, contract, learner):
    verified = learner.verify(q, a, row['id'], None, contract)
    collision, goal, timeout = map(bool, a['flags'][-1])
    positions = np.vstack((a['poses'], a['last_pose']))[:, :2]
    assert np.isfinite(positions).all()
    decision_max = float(np.abs(positions).max())
    physical_max = float(a['max_abs_xy'].max())
    assert physical_max >= decision_max
    limit = row['fullfield_decision_boundary_m']
    boundary = limit is not None and decision_max > limit
    return dict(id=row['id'], safe=goal and not collision and not boundary and not timeout,
                native_goal=goal, collision=collision, timeout=timeout, boundary=boundary,
                decision_max_abs_xy=decision_max, physical_max_abs_xy=physical_max,
                physics=verified['physics'])


def records():
    return sorted(P.OUT.glob('episode_*.npz'))


def get_result(slot, row, actor, contract, learner):
    path = P.OUT / f'episode_{slot:02d}.npz'
    with np.load(path, allow_pickle=False) as a:
        decision = score(row, actor, a, contract, learner)
        evidence = {name: P.digest(a[name].tobytes()) for name in a.files}
    return dict(**decision, record=path.name, sha256=P.digest(path.read_bytes()), fields=evidence)


def run(mode, end, panel):
    import t786_learner as L
    from t665_native import G

    G._real_affinity(0, {14})
    base = L.make_actor()
    contract = {'tasks': {
        row['id']: {'job': dict(row['job'], exact_snapshot=str(P.ROOT / row['reset_snapshot']['path']))}
        for row in panel['rows']
    }}
    baselines = [archive(row, base, contract, L) for row in panel['rows']]
    candidate = L.torch.load(P.ROOT / panel['candidate']['path'], map_location='cpu', weights_only=False)
    assert candidate['base'] == panel['base_actor']['sha256']
    weights = candidate['adapters']
    L.set_adapters(base, weights)
    assert base.phash() == candidate['policy_hash']
    result = []
    observed_native = {}
    started = time.time()
    replay = None
    with ExitStack() as stack:
        if mode == 'main':
            P.save(P.OUT / 'INPUT_CONTRACT.json', contract)
            ctx = multiprocessing.get_context('spawn')
            pools = [stack.enter_context(ProcessPoolExecutor(max_workers=1, mp_context=ctx)) for _ in range(2)]
            starts = [pool.submit(worker_start, i, end, panel) for i, pool in enumerate(pools)]
            ids = [future.result() for future in starts]
            P.save(P.OUT / 'worker_identities.json', [
                dict(pid=pid, startticks=Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19],
                     cgroup=Path(f'/proc/{pid}/cgroup').read_text().strip()) for pid in ids
            ])
            for pair in P.WORKER_PAIRS:
                probes = [pool.submit(worker_run, i, weights, True) for pool, i in zip(pools, pair)]
                assert all(future.result() == 'ZERO_STEP_PASS' for future in probes)
            # All eight resets must qualify within the preflight slice.
            assert time.time() < end - 210
            P.save(P.OUT / 'PREFLIGHT.json', dict(state='PASS', baseline=baselines,
                   reset_checks=[dict(id=row['id'], **row['job']['initial_contract']) for row in panel['rows']],
                   actual_physics=0, elapsed_seconds=time.time() - started))
            for pair in P.WORKER_PAIRS:
                futures = [pool.submit(worker_run, i, weights) for pool, i in zip(pools, pair)]
                for i, future in zip(pair, futures):
                    observed_native[i] = future.result()
        else:
            preflight = P.read(P.OUT / 'PREFLIGHT.json')
            assert preflight['state'] == 'PASS' and preflight['baseline'] == baselines
            assert preflight['actual_physics'] == 0 and len(preflight['reset_checks']) == 8
            assert preflight['reset_checks'] == [
                dict(id=row['id'], **row['job']['initial_contract']) for row in panel['rows']
            ]
            assert P.read(P.OUT / 'INPUT_CONTRACT.json') == contract
        for i, row in enumerate(panel['rows']):
            result.append(get_result(i, row, base, contract, L))
        loss_indices = [i for i, row in enumerate(result) if not row['safe']]
        if loss_indices:
            first = loss_indices[0]
            if mode == 'main':
                observed_native[8] = pools[0].submit(worker_run, 8, weights, False, first).result()
            replay = get_result(8, panel['rows'][first], base, contract, L)
            replay['exact'] = replay['fields'] == result[first]['fields']
        if mode == 'main':
            exits = [pool.submit(Native.close) for pool in pools]
            assert [future.result() for future in exits] == ids
            for i, row in enumerate(result + ([replay] if replay else [])):
                assert observed_native[i] == row['physics']
    assert len(records()) == 8 + bool(replay)
    physical_total = sum(row['physics'] for row in result) + (replay['physics'] if replay else 0)
    commands = 8 + len(records()) + 4
    assert physical_total <= panel['limits']['max_total_physics'] and commands <= panel['limits']['max_commands']
    report = dict(candidate_policy=base.phash(), candidate_checkpoint=panel['candidate'],
                  paired_rows=result, first_loss_replay=replay, old_safe=sum(r['safe'] for r in result),
                  loss_ids=[result[i]['id'] for i in loss_indices],
                  confirmed_first_loss=replay['id'] if replay is not None and replay['exact'] else None,
                  pressure_safe=sum(r['safe'] for r in result[:2]), coverage_safe=sum(r['safe'] for r in result[2:]),
                  existing_new_successes=panel['same_checkpoint_new_success_ids'],
                  native=len(records()), physics=physical_total, commands=commands,
                  audit_new_physics=0, optimizer=0, backward=0)
    if mode == 'audit':
        assert P.read(P.OUT / 'main.json') == report
        for worker in P.read(P.OUT / 'worker_identities.json'):
            stat = Path('/proc') / str(worker['pid']) / 'stat'
            try:
                ticks = stat.read_text().rsplit(')', 1)[1].split()[19]
            except FileNotFoundError:
                continue
            assert ticks != worker['startticks']
    P.save(P.OUT / (mode + '.json'), report)


def main():
    mode = sys.argv[1]
    assert __debug__ and mode in ('main', 'audit')
    assert P.UNITS[mode] in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    a = P.read(P.DOC / 'AUTHORIZATION.json')
    assert a['panel_sha256'] == P.PANEL_SHA and a['units'] == P.UNITS and a['optimizer'] == 0
    end = float(os.environ['STAGE_NIGHT_ACTION_STOP'])
    assert time.time() < end <= a['absolute_end']
    assert P.UNITS[mode] in P.read(P.NIGHT / 'REGISTERED_UNITS.json')['units']
    with (P.RUNS / '.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if mode == 'main':
            P.OUT.mkdir()
        P.save(P.OUT / (mode + '_start.json'), dict(pid=os.getpid(), start=time.time(), end=end))
        try:
            run(mode, end, P.load())
        except BaseException:
            (P.OUT / (mode + '_failure.txt')).write_text(traceback.format_exc())
            raise


if __name__ == '__main__':
    main()
