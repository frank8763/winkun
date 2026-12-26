"""Training-only ranking diagnostic for paired interventions, independent of the Actor.

z is a dimensionless score increasing with predicted clearance. Each row
contains all measured actions of one history, including rows with no feasible
action. Submit the whole training partition, not evaluation or calibration data.
"""
import torch

def feasible_action_ranking(z: torch.Tensor, feasible: torch.Tensor, margin: float) -> torch.Tensor:
    """Mean hinge against the highest unsafe score and the nonnegative cutoff.

    A zero loss with positive margin implies that one threshold between the
    maximal unsafe score and the minimal per-row safe maximum separates at
    least one safe branch of every feasible row from all unsafe branches.
    This implication applies only to the supplied finite set.
    """
    if z.ndim != 2 or z.shape[1] != 4 or z.shape[0] == 0:
        raise ValueError("expected complete nonempty rows of four actions")
    if feasible.dtype != torch.bool or z.shape != feasible.shape or z.device != feasible.device:
        raise ValueError("expected one Boolean feasibility label per action")
    if z.dtype not in (torch.float32, torch.float64) or not torch.isfinite(z).all():
        raise ValueError("all training scores must be observed and finite")
    if not 0 < margin < float('inf'):
        raise ValueError("margin must be positive and finite")
    roots=feasible.any(dim=1)
    if not roots.any() or feasible.all():
        raise ValueError("ranking requires at least one safe action and one unsafe action")
    best_safe=z[roots].masked_fill(~feasible[roots], -torch.inf).amax(dim=1)
    worst_unsafe=z[~feasible].amax()
    # Only one best safe action per feasible root needs to survive. All unsafe
    # branches, including those at infeasible roots, can set the shared cutoff.
    line=worst_unsafe.clamp_min(0)
    return torch.relu(line + margin - best_safe).mean()
