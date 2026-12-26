"""Training-only adapter from local risk predictions to a recurrent Actor.

Only for *fresh*, independent Gaussian draws at a fixed history, using a
fixed continuation. Never treat AR exploration or fixed extreme interventions
as on-policy samples. There is no inference branch or optimizer in this file.
"""
from dataclasses import dataclass
import torch
from paired_cost_gradient import paired_location_gradient
from t965_policy import forward


@dataclass(frozen=True)
class LocalRisk:
    # Minimize penalty along with a task loss. Its value is not a risk estimate.
    penalty: torch.Tensor
    location_gradient: torch.Tensor
    uncorrected_location_gradient: torch.Tensor
    mean_cost: torch.Tensor


def _pack(history):
    if history.ndim != 3 or history.size(2) != 120 or not history.size(0) or not history.size(1):
        raise ValueError("expected [time, batch, 120] packets through the decision")
    if history.requires_grad or not history.is_floating_point() or not torch.isfinite(history).all():
        raise ValueError("expected fixed finite sensor histories")
    return torch.cat((1 - history[:, :, :48], history[:, :, 48:57], history[:, :, 117:119]), -1)


def policy_location(actor, history):
    """Reconstruct the decision using the deployed recurrence from reset."""
    _pack(history)
    return forward(torch, actor, history)[-1]


def local_risk_penalty(actor, history, behavior_mu, latent, sigma, cost, predictor=None, *, cv_weight=1.0):
    """Compute a cost gradient, not a deployable action or a closed-loop return.

    history [T,B,120] ends at the fork. behavior_mu and sigma [B,2] are
    constant data from that decision. latent [B,2,2] contains the unrounded
    draws before tanh. cost [B,2] contains measured outcomes. A frozen
    predictor must take one [T,59] history and one [2] bounded action and
    return a differentiable scalar cost in the same units. Isolate each query to disallow
    gradients from other draws. Training provenance, recorded action identity,
    independent noise streams and fixed continuation require external audit.
    """
    # A coefficient estimated from these same draws can bias the estimator.
    # The caller must freeze it on an independent development partition.
    if type(cv_weight) not in (int, float) or not 0. <= cv_weight <= 1.:
        raise ValueError("expected a frozen real coefficient in [0,1]")
    context = _pack(history)
    batch = history.shape[1]
    for z, expected in ((behavior_mu, (batch, 2)), (latent, (batch, 2, 2)),
                        (sigma, (batch, 2)), (cost, (batch, 2))):
        if (z.shape != expected or z.requires_grad or z.device != history.device or
                z.dtype != history.dtype or not torch.isfinite(z).all()):
            raise ValueError("bad shape, device, precision or attached observation")
    if (sigma <= 0).any():
        raise ValueError("invalid sampling scale")
    mu = policy_location(actor, history)
    if not torch.allclose(mu.detach(), behavior_mu, rtol=0., atol=1e-10):
        raise ValueError("behavior and current policy locations differ")
    plain = paired_location_gradient(latent, sigma, cost)
    gradient = plain
    if predictor is not None:
        if any(layer.training for layer in predictor.modules()) or any(
                p.requires_grad for p in predictor.parameters()):
            raise ValueError("predictor must be independently fitted, frozen and in eval mode")
        predictions = []
        derivatives = []
        for i in range(batch):
            for j in range(2):
                # Do not silently interpret a detached prediction as a
                # zero derivative. That would bias the residual correction.
                z = latent[i, j].detach().clone().requires_grad_(True)
                scalar = predictor(context[:, i], z.tanh())
                if (not isinstance(scalar, torch.Tensor) or scalar.ndim != 0 or
                        scalar.dtype != mu.dtype or scalar.device != mu.device):
                    raise ValueError("expected one scalar cost in policy precision per draw")
                if not scalar.requires_grad:
                    raise ValueError("predictor has no differentiable path to the action")
                derivative, = torch.autograd.grad(scalar, z, allow_unused=True)
                if derivative is None:
                    raise ValueError("predictor has no differentiable path to the action")
                predictions.append(scalar.detach())
                derivatives.append(derivative.detach())
        pred = torch.stack(predictions).reshape(batch, 2)
        dz = torch.stack(derivatives).reshape(batch, 2, 2)
        corrected = paired_location_gradient(latent, sigma, cost,
                                            predicted_cost=pred.detach(), predicted_dz=dz.detach())
        gradient = plain + cv_weight * (corrected - plain)
    if not torch.isfinite(gradient).all():
        raise ArithmeticError("non-finite blended derivative")
    # Only one path through mu. Zero forward value prevents confusing the
    # surrogate with a measured risk. Apply the penalty with a positive sign
    # in a minimizing optimizer, or a negative sign for reward ascent.
    penalty = ((mu - mu.detach()) * gradient.detach()).sum(-1).mean()
    return LocalRisk(penalty, gradient, plain, cost.mean())


def frozen_coefficient(reference, corrected):
    """Minimize empirical second moment on separate development pairs.

    Both tensors must be matching unweighted estimates, [N,2], on the same
    draws. Use on a different split, never on the pairs to be corrected.
    Clipping avoids sign inversion or extrapolation. No grid search.
    """
    if (reference.ndim != 2 or reference.shape[1] != 2 or reference.shape[0] < 2 or
            corrected.shape != reference.shape or corrected.dtype != reference.dtype or
            corrected.device != reference.device or not reference.is_floating_point()):
        raise ValueError("matched two-control development estimates required")
    if any(x.requires_grad or not torch.isfinite(x).all() for x in (reference, corrected)):
        raise ValueError("expected detached finite development gradients")
    base=reference.double()
    delta=corrected.double()-base
    den=delta.square().sum()
    if den.item()==0.:
        return 0.
    beta=-(base*delta).sum()/den
    if not torch.isfinite(beta):
        raise ArithmeticError("invalid second moment")
    return beta.clamp(0.,1.).item()

