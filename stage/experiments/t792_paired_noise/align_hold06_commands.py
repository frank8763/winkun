"""Read-only alignment of executed commands on both archived hold_task6_06 histories."""
import json
import os

import autonomous_margin_panel as panel
from align_old_command_prefix import COMMAND_THRESHOLD, PERSISTENCE, first_run
from project_drive_update import single_row_commands


P, E = panel.P, panel.E
TASK = 'hold_task6_06'


def summarize(np, values, steps):
    changed = np.flatnonzero(values)
    persistent = first_run(np, values, steps)
    if persistent is not None:
        start = persistent['start_decision']
        valid = (np.abs(values[start:]) >= COMMAND_THRESHOLD) & (
            np.sign(values[start:]) == np.sign(values[start]))
        interrupted = np.flatnonzero(~valid)
        stop = start + int(interrupted[0]) if interrupted.size else len(values)
        persistent.update(run_end_physics=int(steps[stop]), holds=stop-start)
    return dict(first_bit_change_physics=int(steps[changed[0]]) if changed.size else None,
                first_persistent=persistent, rms=float(np.sqrt(np.mean(values**2))),
                max_abs=float(np.abs(values).max()))


def main():
    resources = panel.Parent.Resources
    resources.require_available()
    assert os.sched_getaffinity(0) == {14}
    logic = panel.R.load_logic()
    L, np = logic.L, logic.np
    torch = L.torch
    baseline_doc = E.INITIAL_DOC / 'isolated_resume'
    baseline = P.read(baseline_doc / 'AUDIT_RECONCILIATION.json')
    assert baseline['state'] == 'PASS_AFTER_SERIALIZATION_RECONCILIATION'
    report = P.read(panel.DOC / 'RESULTS.json')
    assert report['independent_audit'] and P.read(panel.DOC / 'POST_FINALIZER_CHECK.json')['backup_complete']
    baseline_row = baseline['result']['panels']['W'][1]
    failure_row = report['result']['panel'][1]
    assert baseline_row['task'] == failure_row['task'] == TASK
    assert baseline_row['safe'] and failure_row['collision']
    base_run = P.RUNS / 't792_two_arm_replay_resumed'
    base_path, fail_path = base_run / 'episode_09.npz', panel.OUT / 'episode_01.npz'
    checkpoint_path = panel.OUT / 'candidate.pt'
    inventory = P.read(panel.DOC / 'evidence_sync/INVENTORY.json')['files']
    candidate_meta = next(row for row in inventory if P.ROOT / row['path'] == checkpoint_path)

    def checked(path, sha):
        return P.checked(dict(path=str(path.relative_to(P.ROOT)), sha256=sha))

    old = logic.load(checked(base_path, baseline_row['raw_sha256']))
    failed = panel.restore_record(logic, logic.load(checked(fail_path, failure_row['raw_sha256'])))
    weighted_meta = baseline['result']['checkpoints']['W']
    weighted_state = torch.load(checked(base_run / 'after_W.pt', weighted_meta['file_sha256']),
                                map_location='cpu', weights_only=False)
    assert L.M.digest(weighted_state) == weighted_meta['state_sha256']
    candidate_state = torch.load(P.checked(candidate_meta), map_location='cpu', weights_only=True)
    assert candidate_state['policy'] == panel.EXPECTED == report['result']['candidate_policy_sha256']
    w, candidate = L.make_actor(), L.make_actor()
    L.set_adapters(w, weighted_state['adapters'])
    L.set_adapters(candidate, candidate_state['adapters'])
    assert w.phash() == weighted_state['policy_hash'] and candidate.phash() == panel.EXPECTED
    assert L.M.L.fixed_hash(w) == L.M.L.fixed_hash(candidate)
    recorded_job = P.read(panel.DOC / 'INPUT_CONTRACT.json')['tasks'][TASK]
    baseline_job = P.read(baseline_doc / 'INPUT_CONTRACT.json')['tasks'][TASK]
    assert recorded_job == baseline_job
    cap = recorded_job['job']['case']['step_cap']
    assert L.verify(w, old, TASK, None, dict(tasks={TASK: recorded_job}))['safe']
    assert logic.record_audit.structure(failed, autonomous_task=TASK, step_cap=cap)['collision']
    logic.record_audit.causal(failed, candidate, torch, autonomous=True)
    for field in ('scene', 'goal', 'initial'):
        assert logic.same(old[field], failed[field])
    assert logic.same(old['states'][0], failed['states'][0])

    shared = min(len(old['states']), len(failed['states']))
    assert logic.same(old['counts'][:shared-1], failed['counts'][:shared-1])
    gaps = np.linalg.norm(old['poses'][:shared, :2] - failed['poses'][:shared, :2], axis=1)
    physics_before = np.r_[0, np.cumsum(failed['counts'], dtype=np.int64)]
    separated = np.flatnonzero(gaps >= .01)
    comparison = {}
    for name, record, owner in (('failure', failed, 'candidate'), ('success', old, 'w')):
        states = record['states']
        steps = np.r_[0, np.cumsum(record['counts'], dtype=np.int64)]
        noise = torch.zeros((len(states), 2), dtype=torch.float64)
        commands = {key: single_row_commands(logic, actor, states, noise).numpy()
                    for key, actor in (('w', w), ('candidate', candidate))}
        assert logic.same(commands[owner], record['actions'])
        delta = commands['candidate'].astype('f8') - commands['w']
        channel = {key: summarize(np, delta[:, i], steps)
                   for i, key in enumerate(('drive', 'steer'))}
        rows = [dict(decision=i, physics=int(steps[i]), w=commands['w'][i].tolist(),
                     candidate=commands['candidate'][i].tolist(), delta=delta[i].tolist(),
                     archived_xy_gap_m=float(gaps[i]) if i < shared else None)
                for i in range(len(states))]
        comparison[name] = dict(channels=channel, rows=rows)
    resources.require_available()
    assert os.sched_getaffinity(0) == {14}
    print(json.dumps(dict(
        task=TASK, native=0, physics=0, optimizer=0,
        threshold=COMMAND_THRESHOLD, consecutive_holds=PERSISTENCE, difference='candidate_minus_W',
        source_sha256=dict(success=baseline_row['raw_sha256'], failure=failure_row['raw_sha256'],
                           w_checkpoint=weighted_meta['file_sha256'],
                           candidate_checkpoint=candidate_meta['sha256']),
        common_initial_bytes=True, self_history_actions_bitwise=True,
        first_xy_gap_ge_1cm_physics=int(physics_before[separated[0]]) if separated.size else None,
        comparison=comparison), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
