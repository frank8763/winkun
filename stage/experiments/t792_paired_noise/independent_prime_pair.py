"""Test the saved W-prime and D-prime at the single locked old-task start."""
from pathlib import Path
import sys

import terminal_anchored_pair as anchor


screen, panel, runner, P = anchor.screen, anchor.panel, anchor.runner, anchor.P
TASK = anchor.TASK
FIXED = panel.BASE / 'fixed_batch_gate'
DOC = panel.BASE / 'independent_prime_pair'
OUT = P.RUNS / 't792_independent_prime_pair'
ENTRY = Path(__file__).resolve()
LIMITS = dict(main=90, audit=25, sync=45)
PREFIX = 'stage-day-t792-independent-prime'
UNITS = {mode: f'{PREFIX}-{mode}.service' for mode in LIMITS}
SUPERVISOR = f'{PREFIX}-supervisor.service'

screen.PLAN = FIXED / 'INDEPENDENT_D_PRIME_PAIR.json'
screen.PHYSICS = 70002
screen.ADMISSION_MIB, screen.OUTER_SECONDS = 26, 220
screen.HARD_STOP = float('inf')
screen.CONDITIONAL_W_REPLAY, screen.PAIR_SECONDS = True, 65
screen.USER_SOURCE = '批准本轮准入+26 MiB；只在 dev_task6_13 比较保存的 W′、D′，W′失败且D′成功才复现W′。'
screen.DOC = P.DOC = runner.DOC = panel.DOC = screen.Parent.DOC = DOC
screen.OUT = runner.OUT = panel.OUT = screen.Parent.OUT = OUT
screen.PATHS = runner.PATHS = [path.relative_to(P.ROOT) for path in (Path(screen.__file__), ENTRY, DOC)]
screen.UNITS = runner.UNITS = UNITS
screen.SUPERVISOR = runner.SUPERVISOR = SUPERVISOR
screen.LIMITS = runner.LIMITS = runner.STOP_LIMITS = LIMITS
screen.ENTRY = runner.ENTRY = ENTRY
panel.OWN, panel.ADMISSION = 1638400, 10721479884 + 26*2**20


def contract():
    spec = P.read(screen.PLAN)
    assert spec['task'] == TASK and spec['order'] == ['W_prime', 'D_prime']
    repeat = spec['budget']['with_conditional_w_replay']
    assert (repeat['native'], repeat['physics'], repeat['commands']) == (3, 70002, 6)
    assert repeat['runs_added_bytes'] == panel.OWN
    assert spec['record_slot_bytes'] == screen.SLOT and spec['worst_fixture_bytes'] <= screen.SLOT
    old = P.read(panel.BASE / 'TERMINAL_ANCHORED_PAIR.json')
    for key in ('task', 'job', 't501_anchor', 't786_anchor', 'snapshot'):
        assert spec[key] == old[key]
    assert spec['reference_history'] == old['historical_t671']
    job = spec['job']
    assert Path(job['exact_snapshot']) == P.checked(spec['snapshot'])
    assert job['case']['step_cap'] == 23334
    return dict(spec, d_policy_sha256=spec['policies']['D_prime']['policy_sha256']), dict(tasks={TASK: dict(job=job)})


def capacity(logic, spec):
    fixture_path = 'stage/runs/t792_hold06_head_swap/episode_00.npz'
    inventory = P.read(panel.BASE / 'hold06_head_swap/evidence_sync/INVENTORY.json')['files']
    fixture = logic.load(P.checked(next(row for row in inventory if row['path'] == fixture_path)))
    count = 234
    rows = len(fixture['states'])
    np = logic.np
    shaped = {key: np.zeros((value.shape[0]+count-rows, *value.shape[1:]), dtype=value.dtype)
              if value.ndim and value.shape[0] in (rows, rows+1) else value
              for key, value in fixture.items()}
    shaped['task'] = np.asarray(TASK)
    shaped['terminal_json'] = np.zeros(64*1024, dtype=np.uint8)
    worst = len(logic.recording.encode(shaped))
    assert worst == spec['worst_fixture_bytes'] <= screen.SLOT
    return worst


def inputs(logic):
    spec, jobs = contract()
    anchor.verify_terminals(logic, dict(spec, historical_t671=spec['reference_history']))
    L = logic.L
    prior = P.read(FIXED / 'RESULTS.json')['result']
    evidence = P.read(FIXED / 'INDEPENDENT_RECORD_CHECK.json')
    assert evidence['records'] == 13 and evidence['d_reconstruction']['rule_equal']
    assert P.read(FIXED / 'EVIDENCE_REMOTE_RECEIPT.json')['state'] == 'FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED'
    actors = {}
    for arm in ('W', 'D'):
        lock = spec['policies'][arm+'_prime']
        path = P.checked(dict(path=lock['path'], sha256=lock['file_sha256']))
        meta = prior[arm.lower()+'_checkpoint']
        assert lock['file_sha256'] == meta['file_sha256']
        saved = L.torch.load(path, map_location='cpu', weights_only=arm == 'D')
        assert L.M.digest(saved) == meta['state_sha256']
        q = actors[arm] = L.make_actor()
        L.set_adapters(q, saved['adapters'])
        assert q.phash() == lock['policy_sha256'] == saved['policy' if arm == 'D' else 'policy_hash']
        assert not any(p.requires_grad for p in q.parameters())
    assert L.M.L.fixed_hash(actors['W']) == L.M.L.fixed_hash(actors['D'])
    prior_jobs = P.read(FIXED/'INPUT_CONTRACT.json')['tasks']
    new = panel.E.check.NEW_IDS
    verified = [row for row in prior['rows'] if row['stage'] == 'D_panel' and row['task'] in new]
    assert tuple(row['task'] for row in verified) == new
    for row in verified:
        path = P.RUNS / 't792_fixed_batch_gate' / row['record']
        task = row['task']
        replay = panel.read_episode(logic, actors['D'], path, task, prior_jobs[task]['job'])
        assert dict(replay, record=path.name, stage='D_panel', seed=None) == row and row['safe']
    return actors, jobs, dict(policy_sha256={name: q.phash() for name, q in actors.items()},
                              old_anchors=[TASK], archived_d_new=list(new),
                              proposal_sha256=P.sha(screen.PLAN.read_bytes()),
                              capacity_bytes=capacity(logic, spec), native=0, physics=0)


screen.contract, screen.inputs = contract, inputs

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode in ('main', 'audit'):
        screen.scientific(mode)
    else:
        {'preflight': screen.preflight, 'launch': screen.launch,
         'supervise': runner.supervise, 'transport': runner.transport}[mode]()
