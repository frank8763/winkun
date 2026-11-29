"""One fixed overlapping-support construction; no Stage imports or policy loads.

This inherited kernel is not assumed positive definite. Numerical rejection is
terminal for this construction: no regularization, pinv, radius or seed search.
"""
import torch

CONDITION_LIMIT = 1e8
BACKWARD_ERROR_LIMIT = 1e-12


class Infeasible(ValueError):
    pass


def basis(features, centers, radii):
    # Preserve T694/T703 arithmetic, including squared-distance reduction.
    return torch.relu(1 - ((features[..., None, :] - centers) ** 2).sum(-1)
                      / radii.square()).square()


def fixed_radii(old, centers, guard=lambda: None, chunk=128):
    if old.dtype != torch.float64 or centers.dtype != torch.float64:
        raise Infeasible('Distances must use float64')
    if old.ndim != 2 or centers.ndim != 2 or not len(old) or len(centers) < 2:
        raise Infeasible('Expected nonempty protected rows and at least two centers')
    if old.shape[1] != centers.shape[1]:
        raise Infeasible('Feature dimensions differ')
    if not torch.isfinite(old).all() or not torch.isfinite(centers).all():
        raise Infeasible('Nonfinite features')
    near_old = torch.full((len(centers),), float('inf'), dtype=torch.float64)
    near_other = near_old.clone()
    for start in range(0, len(old), chunk):
        guard()
        distance = ((centers[:, None] - old[start:start + chunk]) ** 2).sum(-1)
        near_old = torch.minimum(near_old, distance.min(-1).values)
    for start in range(0, len(centers), chunk):
        guard()
        distance = ((centers[:, None] - centers[start:start + chunk]) ** 2).sum(-1)
        count = min(chunk, len(centers) - start)
        distance[torch.arange(start, start + count), torch.arange(count)] = float('inf')
        near_other = torch.minimum(near_other, distance.min(-1).values)
    baseline = (.49 * torch.minimum(near_old, near_other).sqrt()).float()
    candidate = (.49 * near_old.sqrt()).float()
    if not (torch.isfinite(candidate).all() and (candidate > 1e-10).all()
            and (candidate.double() < near_old.sqrt()).all()):
        raise Infeasible('Quantized old-protection radius infeasible')
    if not (torch.isfinite(baseline).all() and (baseline > 1e-10).all()):
        raise Infeasible('Baseline source isolation infeasible; do not merge duplicates')
    for start in range(0, len(old), chunk):
        guard()
        if basis(old[start:start + chunk], centers, candidate.double()).any():
            raise Infeasible('Protected basis is not exactly zero')
    return baseline, candidate


def solve_once(matrix, residual, guard=lambda: None):
    if matrix.dtype != torch.float64 or residual.dtype != torch.float64:
        raise Infeasible('The one solve must use float64')
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise Infeasible('Interpolation matrix must be square')
    if residual.shape != (len(matrix), 2):
        raise Infeasible('Expected two command residuals per center')
    if not torch.isfinite(matrix).all() or not torch.isfinite(residual).all():
        raise Infeasible('Nonfinite interpolation input')
    guard()
    singular_values = torch.linalg.svdvals(matrix)
    condition = float(singular_values[0] / singular_values[-1])
    if not torch.isfinite(torch.tensor(condition)) or condition > CONDITION_LIMIT:
        raise Infeasible(f'Condition gate failed: {condition}')
    guard()
    try:
        weights = torch.linalg.solve(matrix, residual)
    except RuntimeError as error:
        raise Infeasible('One general solve failed; no rescue') from error
    guard()
    error = torch.linalg.vector_norm(matrix @ weights - residual)
    denominator = (torch.linalg.matrix_norm(matrix) * torch.linalg.vector_norm(weights)
                   + torch.linalg.vector_norm(residual))
    backward = float(error / denominator) if denominator else float(error)
    if not torch.isfinite(weights).all() or not backward <= BACKWARD_ERROR_LIMIT:
        raise Infeasible(f'Backward-error gate failed: {backward}')
    off = matrix.clone()
    off.fill_diagonal_(0)
    return weights, dict(condition_2=condition, normalized_backward_error=backward,
                         off_diagonal_nonzero=int(torch.count_nonzero(off)),
                         matrix_asymmetry_max=float((matrix - matrix.T).abs().max()),
                         maximum_abs_weight=float(weights.abs().max()),
                         maximum_abs_residual=float(residual.abs().max()),
                         solve_count=1, regularization=0, radius_search=0)


def construct(old, centers, residual, guard=lambda: None):
    baseline, radii = fixed_radii(old, centers, guard)
    rows = []
    for start in range(0, len(centers), 128):
        guard()
        rows.append(basis(centers[start:start + 128], centers, radii.double()))
    matrix = torch.cat(rows)
    weights, report = solve_once(matrix, residual, guard)
    report.update(old_basis_exact_zero=True, expanded_radii=int((radii > baseline).sum()),
                  stored_radius_dtype='float32', evaluated_radius_dtype='float64')
    if report['expanded_radii'] == 0:
        raise Infeasible('No radius changed: ablation has no functional distinction')
    return radii, weights, report
