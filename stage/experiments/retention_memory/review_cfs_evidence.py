"""Reconcile saved C/F/S evidence and size the five missing evaluations.

Standard library only. No model loading, forward pass, optimizer or simulator.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT/'stage/docs/closeout_20261202'
INPUTS = {}


def read(path):
    payload = path.read_bytes()
    INPUTS[str(path.relative_to(ROOT))] = hashlib.sha256(payload).hexdigest()
    return json.loads(payload)


def main():
    start = time.monotonic()
    completed = DOC/'cfs_closed_loop'
    historical = ROOT/'stage/docs/day_20261201/t792/fixed_batch_gate'
    result_path = completed/'RESULTS.before_cost_reconciliation.json'
    if not result_path.exists():
        result_path = completed/'RESULTS.json'
    results = read(result_path)
    fixed = read(historical/'RESULTS.json')
    check = read(historical/'INDEPENDENT_RECORD_CHECK.json')
    assert check['state'] == 'INDEPENDENT_FULL_RECORD_AND_SAVED_MODEL_CHECK_PASS'
    assert check['records'] == 13
    lock = read(ROOT/'stage/docs/day_20261201/t792/CONSTRAINED_PPO_NEXT_LOCK.json')
    frozen = read(ROOT/'stage/runs/t792_cfs_saved_history_qualification/frozen.json')
    for arm, row in frozen['core']['candidates'].items():
        path = ROOT/f'stage/runs/t792_cfs_saved_history_qualification/{arm}.pt'
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == row['file_sha256'], arm
        assert row['policy_sha256'] == lock['policies'][arm]['expected_policy_sha256']
        INPUTS[str(path.relative_to(ROOT))] = digest
    tasks = lock['evaluations']
    assert tasks == ['dev_task6_21', 'hold_task6_06',
                     't502_field_sector2_offset1', 't502_field_sector5_offset1']
    prior = []
    for arm, stages in [('W_prime', ('W_old', 'W_new')), ('D_prime', ('D_panel',))]:
        rows = [r for r in fixed['result']['rows'] if r['stage'] in stages]
        assert [r['task'] for r in rows] == tasks
        prior.append(dict(arm=arm, old_losses=sum(not r['safe'] for r in rows[:2]),
                          recent_safe=sum(r['safe'] for r in rows[2:]),
                          scientific_records_independently_checked=True,
                          original_actor_trace_bitwise=check['optimizer_trace_bitwise']))
    assert results['audit']['state'] == 'PASS'
    assert results['physics'] == 141298 and results['total_attempted_commands'] == 15
    rows = results['audit']['rows']
    assert len(rows) == 7 and all(r['safe'] for r in rows)
    for index, row in enumerate(rows):
        path = ROOT/f'stage/runs/t792_cfs_closed_loop/execution/episode_{index:02d}.npz'
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == row['raw_sha256']
        INPUTS[str(path.relative_to(ROOT))] = digest
    partial = ROOT/'stage/runs/t792_cfs_closed_loop/execution/partial_07.npz'
    digest = hashlib.sha256(partial.read_bytes()).hexdigest()
    assert digest == results['audit']['partial']['raw_sha256']
    INPUTS[str(partial.relative_to(ROOT))] = digest
    missing = [('F', tasks[3])] + [('S', task) for task in tasks]
    slots = {23334: 448*1024, 34697: 576*1024}
    jobs = [dict(arm=arm, task=task, step_cap=lock['task_inputs'][task]['step_cap'],
                 record_slot_bytes=slots[lock['task_inputs'][task]['step_cap']])
            for arm, task in missing]
    physics = sum(j['step_cap'] for j in jobs)
    assert physics == 150759
    data_bytes = sum(j['record_slot_bytes'] for j in jobs)
    assert data_bytes == 2686976
    total = sum(p.stat().st_size for p in (ROOT/'stage/runs').rglob('*') if p.is_file())
    free = os.statvfs(ROOT)
    admission, margin, own = 10721479884, 128*1024**2, 3*1024**2
    headroom = admission-total-margin-own
    assert headroom >= 0 and total+own <= 10*1024**3
    assert free.f_bavail*free.f_frsize >= 40*1024**3
    launch = read(completed/'ACTUAL_SYNC_LAUNCH.json')
    transport = read(completed/'TRANSPORT_AUTHORIZATION.json')
    receipt = read(completed/'EVIDENCE_REMOTE_RECEIPT.json')
    post = read(completed/'POST_FINALIZER_CHECK.json')
    old_cost = read(completed/'SYNC_COST.json')
    command = ['journalctl', '--user', '-u', 'stage-cfs-closed-loop-sync.service',
               '--since', '@'+str(int(transport['epoch'])-2),
               '--until', '@'+str(int(transport['stop'])+2), '-o', 'json', '--no-pager']
    journal = subprocess.run(command, text=True, capture_output=True, check=True)
    events = [json.loads(line) for line in journal.stdout.splitlines()]
    matching = [e for e in events if e.get('USER_INVOCATION_ID') == launch['InvocationID']]
    terminal = [e for e in matching if any(s in e.get('MESSAGE', '') for s in
                ('Main process exited', 'Consumed ', 'Deactivated successfully', 'Succeeded.'))]
    kept = ('__MONOTONIC_TIMESTAMP', '__REALTIME_TIMESTAMP', '_BOOT_ID', 'MESSAGE',
            'USER_UNIT', 'USER_INVOCATION_ID')
    assert matching and post['units']['sync']['MainPID'] == '0'
    lower = receipt['elapsed_s']
    # The post-finalizer timestamp is an upper bound on exit, not an exit time.
    upper = post['epoch']-transport['epoch']
    assert 0 < lower < upper < transport['seconds']
    exact = None
    if terminal:
        exact = (int(terminal[-1]['__MONOTONIC_TIMESTAMP'])-
                 int(launch['ExecMainStartTimestampMonotonic']))/1e6
        assert lower <= exact <= upper
    for name in ('review_cfs_evidence.py', 'resource_isolation_evidence.py',
                 'test_resource_isolation_evidence.py'):
        path = Path(__file__).with_name(name)
        INPUTS[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    cost = dict(
        state='CORRECTED_EXACT_UNIT_TIME' if exact else 'CORRECTED_UNIT_TIME_BOUNDED_NOT_EXACT',
        original_cost=old_cost,
        original_cost_file_preserved=True,
        invocation=launch['InvocationID'],
        matching_journal=[{k: e[k] for k in kept if k in e} for e in matching],
        internal_s=lower,
        observed_unit_s=exact,
        unit_elapsed_lower_bound_s=lower,
        unit_elapsed_upper_bound_s=upper,
        upper_bound_basis='Authorization start precedes process start; finalizer observes PID 0',
        reason='0.000837s measured launch-to-Started notification, not execution duration; ' +
               ('terminal journal accounting is now available' if exact else
                'no matching terminal journal event survives in the inspected action interval'),
        backup_readback_unchanged=True,
    )
    return dict(
        state='SAVED_EVIDENCE_REVIEW_AND_PROPOSED_COMPLETION_ONLY', epoch=time.time(),
        model_loads=0, forward=0, optimizer=0, native=0,
        historical_arms=prior, current_arms=results['arms'],
        parent_recent_tasks_already_safe=True,
        new_acquisition_tested=False,
        C_advantage_over_historical_D_old_count=0,
        C_advantage_over_F_old_count=0,
        C_advantage_over_S_old_count=None,
        completion=dict(
            state='PROPOSED_NOT_REGISTERED_NOT_LAUNCHED', order=jobs,
            native=5, physics=physics, commands=11,
            command_breakdown=dict(start=1, zero_resets=4, collect=5, close=1),
            actor_updates=0, value_updates=0, science_s=180, preflight_s=20,
            main_s=160, audit_s=15, full_backup_s=120, continuous_isolation_s=30,
            time_bounds_measured_for_new_entry=False,
            own_bytes=own, record_slots_bytes=data_bytes, metadata_bytes=own-data_bytes,
            cumulative_native_attempts=results['audit']['attempted_native']+5,
            cumulative_physics_upper=results['physics']+physics,
            cumulative_command_attempts=results['total_attempted_commands']+11,
            increments_over_original_count_caps=dict(native=1, commands=8, physics=0),
            renewal_of_expired_action=False,
            parallel_workers=1,
            resume_partial_simulator_state=False,
        ),
        storage=dict(runs_logical_bytes=total, free_bytes=free.f_bavail*free.f_frsize,
            admission_bytes=admission, hard_bytes=10*1024**3, margin_bytes=margin,
            headroom_after_proposal_bytes=headroom, extra_admission_bytes=0),
        backup_cost_reconciliation=cost,
        input_sha256=INPUTS,
        elapsed_s=time.monotonic()-start,
    )


if __name__ == '__main__':
    print(json.dumps(main(), ensure_ascii=False, indent=2, allow_nan=False))
