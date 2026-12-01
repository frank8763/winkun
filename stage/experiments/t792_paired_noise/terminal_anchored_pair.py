"""Run the two authorized frozen closed loops at one historical loss start."""
from datetime import datetime
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import independent_retention as screen


P, panel, runner = screen.P, screen.panel, screen.runner
TASK = 'dev_task6_13'
DOC = panel.BASE / 'terminal_anchored_pair'
OUT = P.RUNS / 't792_terminal_anchored_pair'
ENTRY = Path(__file__).resolve()
LIMITS = dict(main=65, audit=25, sync=45)
PREFIX = 'stage-day-t792-terminal-anchored'
UNITS = {mode: f'{PREFIX}-{mode}.service' for mode in LIMITS}
SUPERVISOR = f'{PREFIX}-supervisor.service'

screen.PLAN = panel.BASE / 'TERMINAL_ANCHORED_PAIR.json'
screen.TASKS, screen.ORDER = (TASK,), (('W', TASK), ('D', TASK))
screen.PHYSICS, screen.SLOT = 46668, 448*1024
screen.ADMISSION_MIB, screen.OUTER_SECONDS = 20, 195
screen.HARD_STOP = datetime(2026, 12, 1, 20, tzinfo=ZoneInfo('Asia/Shanghai')).timestamp()
screen.USER_SOURCE = '同意本轮准入+20 MiB，按方案在 dev_task6_13 只跑 W 和 D，留出 dev_task6_00。'
screen.DOC = P.DOC = runner.DOC = panel.DOC = screen.Parent.DOC = DOC
screen.OUT = runner.OUT = panel.OUT = screen.Parent.OUT = OUT
screen.PATHS = runner.PATHS = [path.relative_to(P.ROOT) for path in (Path(screen.__file__), ENTRY, DOC)]
screen.UNITS = runner.UNITS = UNITS
screen.SUPERVISOR = runner.SUPERVISOR = SUPERVISOR
screen.LIMITS = runner.LIMITS = runner.STOP_LIMITS = LIMITS
screen.ENTRY = runner.ENTRY = ENTRY
panel.OWN, panel.ADMISSION = 1179648, 10721479884 + 20*2**20


def contract():
    spec = P.read(screen.PLAN)
    assert spec['task'] == TASK and spec['order'] == ['W', 'D']
    budget = spec['budget']
    assert (budget['new_native_max'], budget['physics_max'], budget['commands_max']) == (2, 46668, 5)
    assert budget['worst_fixture_bytes'] <= budget['record_slot_bytes'] == screen.SLOT
    assert budget['output_bytes'] == panel.OWN and budget['min_added_admission_mib'] == 20
    baseline = panel.E.T786_DOC
    declaration = P.read(baseline / 'AUTHORIZATION.json')
    path = baseline / 'INPUT_CONTRACT.json'
    assert declaration['input_contract_sha256'] == P.sha(path.read_bytes())
    archived = P.read(path)['tasks'][TASK]
    job = spec['job']
    assert archived['job'] == job and job['case']['step_cap'] == spec['step_cap'] == 23334
    assert Path(job['exact_snapshot']) == P.checked(spec['snapshot'])
    assert spec['snapshot']['sha256'] == archived['reset_snapshot_sha256']
    assert Path(archived['reference']) == P.checked(spec['t501_anchor'])
    assert spec['t501_anchor']['sha256'] == archived['sha256'] and archived['final_flags'] == [0, 1, 0]
    return spec, dict(tasks={TASK: dict(job=job)})


def verify_terminals(logic, spec):
    np = logic.np
    report = P.read(panel.E.T786_DOC / 'RESULTS.json')
    assert report['independent_audit'] and report['baseline']['raw_hashes'][18] == spec['t786_anchor']['sha256']
    parent = P.checked(spec['t786_anchor'])
    assert parent.name == 'episode_18.npz'
    start = spec['job']['initial_contract']
    with (
        np.load(P.checked(spec['t501_anchor']), allow_pickle=False) as old,
        np.load(parent, allow_pickle=False) as before,
    ):
        assert before['task'].item() == TASK
        assert before['flags'][-1].tolist() == old['end_flags'][-1].tolist() == [0, 1, 0]
        assert logic.same(old['states'][0], before['states'][0])
        assert logic.same(old['initial_native_integration'], before['initial'])
        assert logic.same(old['task_goal_xy'], before['goal'])
        assert before['scene'].item() == bytes(old['scene_sha256']).hex() == start['scene_sha256']
        assert before['goal'].tolist() == start['goal_xy']
        assert P.sha(before['states'][0].tobytes()) == start['initial120_sha256']
        assert P.sha(before['initial'].tobytes()) == start['integration_sha256']
    history = spec['historical_t671']
    audited = P.read(P.checked(history['audit_report']))['audit']
    assert audited['state'] == 'PASS' and TASK in audited['full407']['lost_prior']
    with np.load(P.checked(history), allow_pickle=False) as record:
        assert record['end_flags'][-1].tolist() == [1, 0, 0]
        assert int(record['native_counts'].sum()) == history['physics'] == 14428


def inputs(logic):
    spec, jobs = contract()
    verify_terminals(logic, spec)
    actors = screen.load_actors(logic, spec)
    receipt = dict(policy_sha256={name: q.phash() for name, q in actors.items()},
                   old_anchors=[TASK], archived_d_new=screen.verify_d_new(logic, actors['D']),
                   proposal_sha256=P.sha(screen.PLAN.read_bytes()), native=0, physics=0)
    return actors, jobs, receipt


screen.contract, screen.inputs = contract, inputs

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode in ('main', 'audit'):
        screen.scientific(mode)
    else:
        {'preflight': screen.preflight, 'launch': screen.launch,
         'supervise': runner.supervise, 'transport': runner.transport}[mode]()
