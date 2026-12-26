"""Algebra for a future one-decision cost-gradient study. No policy, learner or simulator.

The two latent drive/steering actions at each fixed history must be independent
draws from the same diagonal Gaussian, before tanh. Scale and continuation are
fixed. An optional control variate must be fitted independently of this pair.
Its derivative must include the tanh chain rule when it uses bounded actions.
This function estimates the derivative of expected cost w.r.t. the Gaussian
location only. It does not estimate a recurrent trajectory gradient.
"""
import torch


def paired_location_gradient(
    latent: torch.Tensor,
    sigma: torch.Tensor,
    cost: torch.Tensor,
    *,
    predicted_cost: torch.Tensor | None = None,
    predicted_dz: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return detached cost derivatives, one two-vector per history.

    Shapes: latent and predicted_dz [batch, 2 draws, 2 controls], sigma
    [batch, 2 controls], costs [batch, 2 draws]. Each derivative must be
    local to its own draw. The caller must check sampling and data separation.
    """
    if latent.ndim != 3 or latent.shape[1:] != (2, 2) or not latent.shape[0]:
        raise ValueError("expected nonempty pairs of two-dimensional actions")
    if latent.dtype not in (torch.float32, torch.float64):
        raise TypeError("use float32 or float64")
    if (predicted_cost is None) != (predicted_dz is None):
        raise ValueError("a predicted cost requires its latent derivative and vice versa")
    fields = [(sigma, latent.shape[:2]), (cost, latent.shape[:2])]
    if predicted_cost is not None:
        fields.extend([(predicted_cost, cost.shape), (predicted_dz, latent.shape)])
    for v, shape in [(latent, latent.shape), *fields]:
        if v.shape != shape or v.device != latent.device or v.dtype != latent.dtype:
            raise ValueError("incompatible shape, device or dtype")
        if not torch.isfinite(v).all():
            raise ValueError("missing or non-finite input")
    if not (sigma > 0).all():
        raise ValueError("Gaussian scales must be positive")
    with torch.no_grad():
        diff = latent[:, 0] - latent[:, 1]
        scores = diff / sigma.square()
        residual = cost if predicted_cost is None else cost - predicted_cost
        estimate = (residual[:, 0] - residual[:, 1]).unsqueeze(-1) * scores * 0.5
        if predicted_dz is not None:
            estimate = estimate + predicted_dz.mean(dim=1)
        if not torch.isfinite(estimate).all():
            raise ArithmeticError("non-finite gradient")
        return estimate

