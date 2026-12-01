"""Run only the sealed four-episode D/W independent old-task screen."""
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

import hold06_panel as runner


P, R, Parent, panel = runner.P, runner.R, runner.Parent, runner.panel
PRIOR_DOC, PRIOR_OUT = runner.DOC, runner.OUT
PLAN = PRIOR_DOC / 'INDEPENDENT_RETENTION_SCREEN.json'
DOC = panel.BASE / 'independent_retention'
OUT = P.RUNS / 't792_independent_retention'
TASKS = ('dev_task7_17', 'dev_task4_22')
ORDER = (('W', TASKS[0]), ('D', TASKS[0]), ('D', TASKS[1]), ('W', TASKS[1]))
LIMITS = dict(main=100, audit=25, sync=45)
SLOT = 448 * 1024
PHYSICS = 84002
ADMISSION_MIB = 18
OUTER_SECONDS = 235
HARD_STOP = float('inf')
CONDITIONAL_W_REPLAY = False
PAIR_SECONDS = None
USER_SOURCE = '同意本轮准入+18 MiB，只跑固定的四次配对闭环，留出 dev_task6_00。'
PREFIX = 'stage-day-t792-independent-retention'
UNITS = {mode: f'{PREFIX}-{mode}.service' for mode in LIMITS}
SUPERVISOR = f'{PREFIX}-supervisor.service'
ENTRY = Path(__file__).resolve()
PATHS = [path.relative_to(P.ROOT) for path in
         (ENTRY, Path(runner.__file__), Path(panel.__file__), DOC)]
P.DOC = runner.DOC = panel.DOC = Parent.DOC = DOC
runner.OUT = panel.OUT = Parent.OUT = OUT
runner.ENTRY, runner.PATHS, runner.LIMITS = ENTRY, PATHS, LIMITS
runner.UNITS, runner.SUPERVISOR = UNITS, SUPERVISOR
panel.OWN, panel.ADMISSION = 2**21, 10721479884 + ADMISSION_MIB * 2**20


def contract():
    proposal = P.read(PLAN)
    assert tuple(row['task'] for row in proposal['tasks']) == TASKS
    assert proposal['arm_order'] == [['W', 'D'], ['D', 'W']]
    assert proposal['record_slot_bytes'] == SLOT
    assert max(row['tested_upper_bytes'] for row in proposal['fixture_shapes']) <= SLOT
    archive = P.read(P.checked(proposal['selection_source']))
    chosen = {row['id']: row for row in archive['rows'] if row['id'] in TASKS}
    jobs = {}
    for item in proposal['tasks']:
        row = chosen[item['task']]
        job = row['job']
        assert job['id'] == row['id'] and job['initial_contract'] == item['initial_contract']
        assert job['case']['step_cap'] == item['step_cap'] and row['baseline_terminal'] == 'SAFE_GOAL'
        assert row['reference'] == item['source'] and row['reset_snapshot'] == item['snapshot']
        assert row['fullfield_decision_boundary_m'] is None
        snapshot = P.checked(item['snapshot'])
        assert Path(job['exact_snapshot']) == Path(item['snapshot']['path'])
        jobs[row['id']] = dict(job=dict(job, exact_snapshot=str(snapshot)))
    assert 2*sum(row['job']['case']['step_cap'] for row in jobs.values()) == PHYSICS
    return proposal, dict(tasks=jobs)


def verify_archives(logic, proposal):
    np = logic.np
    archives = P.read(panel.E.T786_DOC.parent / 't787/RESULTS.json')
    assert archives['independent_audit']
    parent_rows = {row['id']: row for row in archives['results']['paired_rows'] if row['id'] in TASKS}
    for item in proposal['tasks']:
        row = parent_rows[item['task']]
        assert row['sha256'] == item['parent_t786']['sha256'] and row['safe']
        with (
            np.load(P.checked(item['source']), allow_pickle=False) as base,
            np.load(P.checked(item['parent_t786']), allow_pickle=False) as parent,
        ):
            assert parent['task'].item() == item['task']
            assert parent['policy'].item() == archives['results']['candidate_policy']
            assert base['end_flags'][-1].tolist() == parent['flags'][-1].tolist() == [0, 1, 0]
            assert logic.same(base['states'][0], parent['states'][0])
            assert logic.same(base['initial_native_integration'], parent['initial'])
            assert logic.same(base['task_goal_xy'], parent['goal'])
            reset = item['initial_contract']
            assert reset['scene_sha256'] == parent['scene'].item() == bytes(base['scene_sha256']).hex()
            assert reset['integration_sha256'] == P.sha(parent['initial'].tobytes())
            assert reset['initial120_sha256'] == P.sha(parent['states'][0].tobytes())
            assert reset['goal_xy'] == parent['goal'].tolist()


def load_actors(logic, proposal):
    L, torch = logic.L, logic.L.torch
    w_report = P.read(panel.E.INITIAL_DOC / 'isolated_resume/AUDIT_RECONCILIATION.json')
    assert w_report['state'] == 'PASS_AFTER_SERIALIZATION_RECONCILIATION'
    w_info = w_report['result']['checkpoints']['W']
    records = proposal['policies']
    saved_w = torch.load(P.checked(records['W']), weights_only=False, map_location='cpu')
    saved_d = torch.load(P.checked(records['D']), weights_only=True, map_location='cpu')
    assert records['W']['sha256'] == w_info['file_sha256']
    assert L.M.digest(saved_w) == w_info['state_sha256']
    actors = {}
    for name, saved, expected in (('W', saved_w, saved_w['policy_hash']),
                                  ('D', saved_d, proposal['d_policy_sha256'])):
        actor = actors[name] = L.make_actor()
        L.set_adapters(actor, saved['adapters'])
        assert actor.phash() == expected and not any(p.requires_grad for p in actor.parameters())
    assert saved_d['policy'] == actors['D'].phash() != actors['W'].phash()
    assert L.M.L.fixed_hash(actors['D']) == L.M.L.fixed_hash(actors['W'])
    return actors


def verify_d_new(logic, actor):
    old = P.read(PRIOR_DOC / 'RESULTS.json')
    assert old['independent_audit'] and old['result']['new_safe'] == 2
    assert P.read(PRIOR_DOC / 'EVIDENCE_REMOTE_RECEIPT.json')['state'] == (
        'FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED')
    jobs = P.read(PRIOR_DOC / 'INPUT_CONTRACT.json')['tasks']
    tasks = panel.E.check.NEW_IDS
    rows = old['result']['followup'][1:]
    assert tuple(row['task'] for row in rows) == tasks
    for i, row in enumerate(rows, start=3):
        task = row['task']
        assert row['safe'] and row['policy_sha256'] == actor.phash()
        path = runner.checked(PRIOR_OUT / f'episode_{i:02d}.npz', row['raw_sha256'])
        verified = panel.read_episode(logic, actor, path, task, jobs[task]['job'])
        assert dict(verified, arm='D', policy_sha256=actor.phash()) == row
    return list(tasks)


def inputs(logic):
    proposal, jobs = contract()
    verify_archives(logic, proposal)
    actors = load_actors(logic, proposal)
    evidence = dict(policy_sha256={name: q.phash() for name, q in actors.items()},
                    old_anchors=list(TASKS), archived_d_new=verify_d_new(logic, actors['D']),
                    proposal_sha256=P.sha(PLAN.read_bytes()), native=0, physics=0)
    return actors, jobs, evidence


def run_pairs(logic, actors, jobs, evidence, end, main):
    pair_end = end if PAIR_SECONDS is None else end - LIMITS['main'] + PAIR_SECONDS
    if main:
        passed = []
        for task in TASKS:
            job = jobs['tasks'][task]['job']
            assert panel.collect(logic, actors['W'], task, job, 0, pair_end, cancel=True,
                                 check_resources=runner.confirm_threads, record_slot=SLOT) == 'ZERO_STEP_PASS'
            passed.append(task)
        P.save(OUT / 'RESET_PREFLIGHT.json', passed)
    assert P.read(OUT / 'RESET_PREFLIGHT.json') == list(TASKS)
    def episode(i, arm, task):
        job = jobs['tasks'][task]['job']
        if main:
            runner.confirm_threads()
            panel.collect(logic, actors[arm], task, job, i, pair_end if i < len(ORDER) else end,
                          check_resources=runner.confirm_threads, record_slot=SLOT)
        row = panel.read_episode(logic, actors[arm], OUT / f'episode_{i:02d}.npz', task, job,
                                 record_slot=SLOT, boundary_limit=None)
        return dict(row, arm=arm, policy_sha256=actors[arm].phash())

    rows = [episode(i, arm, task) for i, (arm, task) in enumerate(ORDER)]
    lost = {arm: [row['task'] for row in rows if row['arm'] == arm and not row['safe']]
            for arm in ('W', 'D')}
    verdict = ('D_FEWER_LOST' if not lost['D'] and lost['W'] else
               'BOTH_RETAINED_NO_FORGETTING_SIGNAL' if not lost['D'] and not lost['W'] else
               'D_STRICT_GATE_FAILED')
    replay = None
    if CONDITIONAL_W_REPLAY and verdict == 'D_FEWER_LOST':
        assert len(TASKS) == 1 and ORDER == (('W', TASKS[0]), ('D', TASKS[0]))
        if main:
            assert time.time() < end, 'Conditional replay work window'
        replay = episode(2, 'W', TASKS[0])
        originals = [logic.load(OUT / f'episode_{i:02d}.npz') for i in (0, 2)]
        first, second = originals
        exact = first.keys() == second.keys() and all(logic.same(first[key], second[key]) for key in first)
        replay['exact'] = exact
        if not exact:
            verdict = 'W_FAILURE_NOT_EXACT'
    all_rows = rows if replay is None else rows + [replay]
    assert len(list(OUT.glob('episode_*.npz'))) == len(all_rows)
    physics = sum(row['physics'] for row in all_rows)
    assert physics <= PHYSICS
    result = dict(verdict=verdict, rows=rows, lost=lost,
                  archived_d_new=evidence['archived_d_new'], native=len(all_rows), physics=physics,
                  commands=2+len(TASKS)+len(all_rows), optimizer=0, heldout_used=False)
    if CONDITIONAL_W_REPLAY:
        result['conditional_w_replay'] = replay
    return result


def scientific(mode):
    assert UNITS[mode] in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    assert P.read(DOC / 'SOURCE_LOCK.json') == panel.source_lock()
    signal.signal(signal.SIGTERM, runner.fail_on_signal)
    end = float(os.environ['STAGE_NIGHT_ACTION_STOP'])
    logic = R.load_logic()
    actors, jobs, evidence = inputs(logic)
    assert jobs == P.read(DOC / 'INPUT_CONTRACT.json')
    assert evidence == P.read(DOC / 'OFFLINE_PREFLIGHT.json')['verification']
    with (P.RUNS / '.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if mode == 'main':
            panel.storage()
            OUT.mkdir()
            logic.C.OUT, logic.C.DOC = OUT, DOC
            try:
                logic.Native.start(0, end)
                try:
                    assert os.sched_getaffinity(0) == {8}
                    P.save(OUT / 'NATIVE_AFFINITY.json', runner.confirm_threads(narrow=True))
                    result = run_pairs(logic, actors, jobs, evidence, end, True)
                finally:
                    assert logic.Native.close() == os.getpid()
                P.save(OUT / 'main.json', result)
                panel.storage()
            except BaseException:
                (OUT / 'main_failure.txt').write_text(traceback.format_exc())
                raise
        else:
            result = run_pairs(logic, actors, jobs, evidence, end, False)
            assert result == P.read(OUT / 'main.json')
            P.save(OUT / 'audit.json', result)


def preflight():
    runner.confirm_threads()
    logic = R.load_logic()
    _, _, verified = inputs(logic)
    runner.confirm_threads()
    P.save(DOC / 'OFFLINE_PREFLIGHT.json', dict(verification=verified, storage=panel.storage()))


def launch():
    with (DOC / 'launch.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (DOC / 'AUTHORIZATION.json').exists() and not OUT.exists()
        listed = subprocess.check_output(['systemctl', '--user', 'list-units', 'stage-*',
                                          '--state=running', '--no-legend', '--plain'], text=True)
        assert not listed.strip()
        Parent.exited([SUPERVISOR, *UNITS.values()])
        proposal, jobs = contract()
        verified = P.read(DOC / 'OFFLINE_PREFLIGHT.json')['verification']
        assert verified['old_anchors'] == list(TASKS)
        assert verified['policy_sha256']['D'] == proposal['d_policy_sha256']
        assert verified['proposal_sha256'] == P.sha(PLAN.read_bytes())
        started = time.monotonic()
        while True:
            snapshot = Parent.Resources.require_available()
            if time.monotonic() - started >= 30:
                break
            time.sleep(.5)
        P.save(DOC / 'PRE_WINDOW_ISOLATION.json', dict(seconds=time.monotonic()-started, **snapshot))
        native_max = len(ORDER) + int(CONDITIONAL_W_REPLAY)
        auth = dict(outer_stop=min(HARD_STOP, time.time()+OUTER_SECONDS), native=native_max,
                    physics=PHYSICS, commands=2+len(TASKS)+native_max,
                    science_s=LIMITS['main'], audit_s=LIMITS['audit'], transport_s=LIMITS['sync'],
                    own_bytes=panel.OWN,
                    hard_bytes=panel.HARD, admission_bytes=panel.ADMISSION,
                    authorized_increase=ADMISSION_MIB*2**20, policy_sha256=verified['policy_sha256'],
                    units=UNITS, supervisor=SUPERVISOR, order=ORDER,
                    user_source=USER_SOURCE,
                    storage=panel.storage())
        if HARD_STOP != float('inf'):
            auth['campaign_hard_stop'] = HARD_STOP
        if CONDITIONAL_W_REPLAY:
            auth['conditional_w_replay'] = 'Only if W loses and D reaches safely'
            auth['base_pair_science_s'] = PAIR_SECONDS
        P.save(DOC / 'AUTHORIZATION.json', auth)
        P.save(DOC / 'INPUT_CONTRACT.json', jobs)
        P.save(DOC / 'REGISTERED_UNITS.json', dict(units=UNITS, supervisor=SUPERVISOR))
        P.save(DOC / 'SOURCE_LOCK.json', panel.source_lock())
        head = Parent.publish(f'Register the T792 D/W retention order, at most {native_max} episodes', PATHS)
        P.save(DOC / 'SOURCE_REMOTE_RECEIPT.json', dict(commit=head, lsremote_verified=True))
        assert time.time() + sum(LIMITS.values()) + 20 < auth['outer_stop']
        Parent.Resources.require_available()
        Parent.start(SUPERVISOR, auth['outer_stop']-time.time(), '15', '15', '384M',
                     ['/usr/bin/python3', str(ENTRY), 'supervise'], 'supervisor')


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode in ('main', 'audit'):
        scientific(mode)
    else:
        {'launch': launch, 'preflight': preflight, 'supervise': runner.supervise,
         'transport': runner.transport}[mode]()
