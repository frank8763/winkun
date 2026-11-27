"""Draft numerical contract for one fixed support rule; no file/model loading."""
import torch


def source_matrix(centers, radii):
    assert centers.dtype == radii.dtype == torch.float64
    assert centers.ndim == 2 and radii.shape == (len(centers),)
    assert torch.isfinite(centers).all() and torch.isfinite(radii).all()
    assert (radii > 0).all()
    return torch.relu(1-((centers[:, None]-centers[None, :])**2).sum(-1)/radii[None, :].square()).square()


def fixed_rule(old_squared_distance):
    assert old_squared_distance.dtype == torch.float64
    assert torch.isfinite(old_squared_distance).all() and (old_squared_distance > 0).all()
    stored = (.49*old_squared_distance.sqrt()).float()
    assert (stored.double() < old_squared_distance.sqrt()).all()
    return stored


def solve_system(K, target_correction):
    """One LU solve plus exactly two numerical residual refinements. No fallback."""
    assert K.dtype == target_correction.dtype == torch.float64
    assert K.shape == (len(K), len(K)) and target_correction.shape == (len(K), 2)
    assert torch.isfinite(K).all() and torch.isfinite(target_correction).all()
    assert torch.equal(K.diagonal(), torch.ones(len(K), dtype=torch.float64))
    condition = float(torch.linalg.cond(K))
    assert condition <= 1e10, 'Fixed conditioning admission failed; no radius/ridge rescue'
    lu, pivots = torch.linalg.lu_factor(K)
    weights = torch.linalg.lu_solve(lu, pivots, target_correction)
    for _ in range(2):
        weights = weights + torch.linalg.lu_solve(lu, pivots, target_correction-K@weights)
    error = float((K@weights-target_correction).abs().max())
    assert torch.isfinite(weights).all() and error <= 1e-10
    return weights, dict(condition_number=condition, max_absolute_residual=error, residual_refinements=2)


def synthetic_contract():
    torch.set_num_threads(1)
    centers = torch.tensor([[0.], [.25], [1.]], dtype=torch.float64)
    old = torch.tensor([[3.], [-3.]], dtype=torch.float64)
    nearest_old = ((centers[:, None]-old[None, :])**2).sum(-1).min(-1).values
    stored = fixed_rule(nearest_old)
    K = source_matrix(centers, stored.double())
    assert ((K-torch.eye(3, dtype=torch.float64)).abs() > 0).any()
    target = torch.tensor([[.2, -.3], [.4, -.1], [-.1, .5]], dtype=torch.float64)
    weights, info = solve_system(K, target)
    assert not torch.allclose(K@target, target, atol=1e-12, rtol=0)
    assert torch.allclose(K@weights, target, atol=1e-12, rtol=0)
    protected = torch.relu(1-((old[:, None]-centers[None, :])**2).sum(-1)/stored.double().square()).square()
    assert not protected.any()
    rejected = False
    try:
        solve_system(torch.ones(3, 3, dtype=torch.float64), target)
    except AssertionError:
        rejected = True
    assert rejected, 'Singular-system rejection contract'
    return dict(state='PASS_SYNTHETIC_ONLY', overlapping_supports=True, coupled_fit_exact=True,
        protected_basis_zero=True, singular_rejected=True, real_model_loaded=False,
        Actor_updates=0, Value_updates=0, gradients=0, native=0, **info)


if __name__ == '__main__':
    import json
    print(json.dumps(synthetic_contract()))
