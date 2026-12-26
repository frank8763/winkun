"""Check T1158 artifact completeness against the frozen protocol.

This audit is intentionally read-only. It does not call a generator, load a
trajectory, run a simulator, fit a model, or construct a layout.
"""
import hashlib
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parents[2]
OUT = ROOT / 'stage/runs/t817_direction_control/t1158_source_bounds'
FAIL = ROOT / 'stage/runs/t817_direction_control/t1158_source_bounds_failures'
PROTOCOL = ROOT / 'stage/docs/day_20261206/global_static_fixed_panel/T1158_SOURCE_BOUNDS_PROTOCOL.md'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    with path.open() as handle:
        return json.load(handle)


def main():
    protocol_text = PROTOCOL.read_text()
    result = read_json(OUT / 'RESULT.json')
    independent = read_json(OUT / 'INDEPENDENT.json')
    summary = result.get('summary', {})
    with __import__('numpy').load(OUT / 'SUMMARY.npz', allow_pickle=False) as data:
        npz_fields = sorted(data.files)

    # Presence is checked from artifacts, rather than inferred from prose.
    required = {
        'registration': (OUT / 'REGISTRATION.json').is_file(),
        'ast_source_audit': result.get('status') == 'PASS_SOURCE_ONLY' and summary.get('entries') == 10,
        'interval_bounds': all(k in summary for k in ('A_fast', 'A_fast_edge', 'B_fast', 'B_slow')),
        'eight_grid_error_thresholds': all(k in summary for k in (
            'grid', 'critical_epsilon', 'error_thresholds')),
        'eight_counterexamples': all(k in summary for k in (
            'counterexamples', 'counterexample_pairs')),
        'intermediate_point_max_check': 'intermediate_max' in summary,
        'mixed_group_separation': 'mixed_group_separation' in summary,
        'independent_convex_hull': (
            'convex_hull' in independent and
            'critical_epsilon' in independent and
            'convex_hull' in npz_fields
        ),
        'eight_grid_numeric_match': independent.get('eight_grid_match') is True,
        'tolerance_1e_9_record': independent.get('max_numeric_discrepancy_m') is not None,
    }
    failure_files = []
    for path in sorted(FAIL.glob('*')):
        if path.is_file():
            failure_files.append(dict(path=str(path.relative_to(ROOT)), sha256=sha(path), bytes=path.stat().st_size))

    # The current artifact set gives a lower bound on attempts. Unlogged shell
    # starts cannot be reconstructed from the repository and are not counted.
    repeats = {
        'successful_registrations_observed': 1,
        'successful_static_results_observed': 1,
        'retained_static_failure_receipts': sum(
            Path(x['path']).name.startswith('T1158_FAIL_') and
            not Path(x['path']).name.endswith('.INDEX.json')
            for x in failure_files
        ),
        'successful_independent_audits_observed': 1,
        'attempt_count_basis': 'retained files and canonical outputs only',
    }
    completed = [k for k, value in required.items() if value]
    missing = [k for k, value in required.items() if not value]
    audit = dict(
        status='INCOMPLETE_PROTOCOL_AUDIT',
        protocol_sha256=sha(PROTOCOL),
        canonical_result_sha256=sha(OUT / 'RESULT.json'),
        canonical_independent_sha256=sha(OUT / 'INDEPENDENT.json'),
        required_checks=required,
        completed_checks=completed,
        missing_checks=missing,
        npz_fields=npz_fields,
        retained_failure_files=failure_files,
        repeated_runs=repeats,
        source_only=True,
        physics=0,
        policy_queries=0,
        real_rows=0,
        solves=0,
        optimizer_steps=0,
        actor_updates=0,
        actor_gate='NO-GO',
        risk_head_fit=False,
        q_hat_fit=False,
        closed_loop_benefit='NOT_MEASURED',
        remote='NOT_VERIFIED',
        pid=os.getpid(),
        cpu=sorted(os.sched_getaffinity(0)),
        wall_ns=time.time_ns(),
    )
    output = OUT / 'PROTOCOL_AUDIT.json'
    with output.open('x') as handle:
        json.dump(audit, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write('\n')
    assert read_json(output) == audit
    print(json.dumps(audit, sort_keys=True))


if __name__ == '__main__':
    main()
