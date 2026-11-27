"""Declared, deliberately biased finite approach-occupancy diagnostic return."""
import numpy as np


def components(a, row):
    assert row['complete'] and not row['administrative_censor']
    k = int(a['recovery_first'])
    counts = a['native_counts'].astype(np.int64)
    cap = row['request']['job']['case']['step_cap']
    horizon = int(cap - counts[:k].sum())
    remaining = counts[k:]
    assert horizon > 0 and 0 < remaining.sum() <= horizon
    distance = 10. * a['states'][k:, 48].astype(np.float64)
    entry = float(distance[0])
    quality = np.clip((entry - distance) / max(entry, .3), -1., 1.)
    field = 'fullfield_start_pose' in row['request']['job']
    invalid = (np.abs(a['poses'][k:, :2]) > 7).any(axis=1) if field else np.zeros(len(remaining), bool)
    assert bool(invalid.any()) == bool(row.get('field_boundary', False))
    unsafe = bool(row['collision'] or invalid.any())
    safe = bool(row['success'] and not unsafe)
    first = int(np.flatnonzero(invalid)[0]) if invalid.any() else len(remaining)
    # The applicable boundary gate observes decision-start poses. Do not claim
    # unrecorded continuous-time boundary monitoring or backdate the event.
    used = int(remaining[:first].sum())
    integral = float(np.dot(remaining[:first], quality[:first]))
    if invalid.any():
        integral -= horizon - used
    else:
        tail = horizon - int(remaining.sum())
        integral += tail * (1. if safe else -1. if unsafe else 0.)
        if row['timeout']:
            assert tail == 0, 'A real task timeout must exhaust the original cap'
    occupancy = integral / horizon
    assert -1.000000000001 <= occupancy <= 1.000000000001
    value = float(safe) - float(unsafe) + .25 * occupancy
    return dict(safe_GOAL=int(safe), unsafe=int(unsafe), occupancy=occupancy,
        return_value=value, entry_distance=entry, remaining_native=horizon,
        first_recorded_invalid_suffix_index=first if invalid.any() else None,
        original_environment_reward_unchanged=True)
