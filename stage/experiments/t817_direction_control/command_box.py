"""Shortest move satisfying the linearized recovery, old command, and PPO bounds."""

import numpy as np


MAX_DUAL_COORDINATES = 12000
PROJECTION_TOLERANCE = 1e-9


def linearized_old_bounds(jacobian, raw, old_commands, origin_offset, margin):
    """Translate the actual-command margin through clipping, then linearize raw values."""
    guard = np.finfo(np.float32).eps
    lower = old_commands - margin + guard
    upper = old_commands + margin - guard
    raw_at_origin = raw - jacobian @ origin_offset
    use_lower = lower > -1
    use_upper = upper < 1
    rows = np.concatenate((jacobian[use_lower], -jacobian[use_upper]))
    rhs = np.concatenate((lower[use_lower] - raw_at_origin[use_lower],
                          raw_at_origin[use_upper] - upper[use_upper]))
    return rows, rhs


def closest_point(rows, bounds, radius, working_set_polish=False):
    """Project zero onto linear halfspaces with a bounded dual-coordinate solve."""
    lengths = np.linalg.norm(rows, axis=1)
    usable = lengths > 1e-12
    if (bounds[~usable] > 0).any():
        return None, {"state": "CONSTANT_LINEAR_CONSTRAINT_UNSATISFIED"}
    rows = rows[usable] / lengths[usable, None]
    bounds = bounds[usable] / lengths[usable]
    gram = rows @ rows.T
    multipliers = np.zeros_like(bounds)
    influence = np.zeros_like(bounds)
    steps = 0
    for _ in range(MAX_DUAL_COORDINATES):
        correction = np.maximum((bounds - influence) / gram.diagonal(), -multipliers)
        coordinate = int(np.argmax(np.abs(correction)))
        change = correction[coordinate]
        if abs(change) <= PROJECTION_TOLERANCE:
            break
        multipliers[coordinate] += change
        influence += change * gram[:, coordinate]
        steps += 1
    initial_violation = max(0., float((bounds - influence).max()))
    polish_steps = 0
    if working_set_polish and initial_violation > PROJECTION_TOLERANCE:
        from command_box_working_set import polish

        multipliers, polish_steps = polish(gram, bounds, multipliers, PROJECTION_TOLERANCE)
    point = rows.T @ multipliers
    residual = bounds - rows @ point
    norm = float(np.linalg.norm(point))
    lower_bound = float(bounds @ multipliers) - .5 * norm**2
    note = dict(
        constraint_rows=len(bounds), dual_coordinates=steps, proposal_norm=norm,
        normalized_primal_violation=max(0., float(residual.max())),
        normalized_projected_dual_residual=float(np.abs(np.maximum(residual, -multipliers)).max()),
        dual_lower_bound_minimum_half_norm_squared=lower_bound,
    )
    if working_set_polish:
        note.update(polish_steps=polish_steps, normalized_violation_before_polish=initial_violation)
    if lower_bound > .5 * radius**2 + 1e-12:
        note["state"] = "LINEARIZED_MINIMUM_EXCEEDS_RADIUS"
        return None, note
    if note["normalized_primal_violation"] > PROJECTION_TOLERANCE or norm > radius:
        note["state"] = "NO_VALID_PROPOSAL_WITHIN_SOLVER_LIMIT"
        return None, note
    note["state"] = "LINEARIZED_PROPOSAL_QUALIFIED"
    return point, note
