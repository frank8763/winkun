"""Guard a linear PPO correction against normalization of roundoff."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class DirectionCheck:
    status: str
    ppo_projection: str
    ppo_adjusted: bool
    resolution: float
    ppo_projected_ratio: float
    row_max_residual: float | None = None
    ppo_slope: float | None = None
    ppo_slope_state: str | None = None
    old_gain: float | None = None
    direction: np.ndarray | None = None


def _dot_with_error(a, b):
    with np.errstate(over="raise", invalid="raise"):
        products = a * b
    # Binary64 product rounding plus a margin for the final fsum rounding.
    bound = 2.0 * np.finfo(np.float64).eps * math.fsum(np.abs(products))
    return math.fsum(products), bound


def guarded_direction(
    jacobian, row_basis, old_descent, ppo_gradient, radius, *,
    projector_uncertainty, max_row_residual,
):
    """Return a linear proposal for a separate finite check, if admissible.

    The caller owns the relative uncertainty of the computed projector and the
    original Jacobian row limit. An unresolved PPO slope is reported explicitly.
    """
    j, basis, old, ppo = (
        np.asarray(x, dtype=np.float64)
        for x in (jacobian, row_basis, old_descent, ppo_gradient)
    )
    if old.ndim != 1 or not old.size or ppo.shape != old.shape:
        raise ValueError("Old and PPO gradients must have the same nonempty vector shape")
    if j.ndim != 2 or basis.ndim != 2 or j.shape[1] != old.size or basis.shape[1] != old.size:
        raise ValueError("Jacobian and row basis must use the gradient coordinates")
    if not all(np.isfinite(x).all() for x in (j, basis, old, ppo)):
        raise ValueError("Linear inputs must be finite")
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Radius must be finite and positive")
    if not 0 <= projector_uncertainty < 1 or not math.isfinite(max_row_residual) or max_row_residual < 0:
        raise ValueError("Projector uncertainty and row limit must be finite nonnegative bounds")

    gram_error = 0.0
    if len(basis):
        gram_error = float(np.linalg.norm(basis @ basis.T - np.eye(len(basis)), ord=np.inf))
        if not math.isfinite(gram_error) or gram_error >= 1:
            raise ValueError("Row basis is too far from orthonormal")
    dimension_roundoff = old.size * np.finfo(np.float64).eps / 2
    gamma = dimension_roundoff / (1 - dimension_roundoff)
    resolution = min(1.0, projector_uncertainty + gram_error + 4 * gamma)

    descent = old - basis.T @ (basis @ old)
    tangent = ppo - basis.T @ (basis @ ppo)
    old_norm, ppo_norm, tangent_norm = math.hypot(*old), math.hypot(*ppo), math.hypot(*tangent)
    if not all(math.isfinite(norm) for norm in (old_norm, ppo_norm, tangent_norm)):
        raise ValueError("Gradient norms must be finite")
    ratio = tangent_norm / ppo_norm if ppo_norm else 0.0
    if not tangent_norm:
        projection = "ZERO"
    elif ratio <= resolution:
        projection = "UNRESOLVED"
    else:
        projection = "RESOLVED"

    adjusted = False
    if projection == "RESOLVED":
        unit_tangent = tangent / tangent_norm
        alignment, alignment_error = _dot_with_error(descent, unit_tangent)
        if alignment < -alignment_error:
            descent -= alignment * unit_tangent
            adjusted = True

    norm = math.hypot(*descent)
    if not math.isfinite(norm):
        raise ValueError("Projected descent norm must be finite")
    if not old_norm or norm <= resolution * old_norm:
        return DirectionCheck("NO_RESOLVED_OLD_DIRECTION", projection, adjusted, resolution, ratio)

    direction = radius * (descent / norm)
    residual = max(
        (abs(value) + error for value, error in (_dot_with_error(row, direction) for row in j)),
        default=0.0,
    )
    ppo_slope, ppo_error = _dot_with_error(ppo, direction)
    ppo_slope_state = (
        "NEGATIVE" if ppo_slope < -ppo_error
        else "POSITIVE" if ppo_slope > ppo_error
        else "UNRESOLVED_AT_ZERO"
    )
    old_gain, old_error = _dot_with_error(old, direction)
    if residual > max_row_residual:
        status = "ORIGINAL_ROW_LIMIT_FAILED"
    elif ppo_slope_state == "NEGATIVE":
        status = "ORIGINAL_PPO_SLOPE_FAILED"
    elif old_gain <= old_error:
        status = "ORIGINAL_OLD_GAIN_UNRESOLVED"
    else:
        status = "FINITE_CHECK_ELIGIBLE"
    return DirectionCheck(
        status, projection, adjusted, resolution, ratio, residual, ppo_slope,
        ppo_slope_state, old_gain, direction if status == "FINITE_CHECK_ELIGIBLE" else None,
    )
