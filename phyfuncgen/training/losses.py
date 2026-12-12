"""Reward-weighted flow matching with KL regularisation toward the pretrained model.

The simulator is not differentiable, so no gradient passes through it.  A reward
reaches the gradient only as the binary label ``y`` of a geometry the generator
produced earlier::

    loss = mean(y * L_fm(x0)) + kl_weight * mean(|v_theta - v_pre|^2)

``L_fm`` is the flow-matching loss of a geometry's sparse-structure latent
``x0``: lowering it makes the generator more likely to produce that geometry,
raising it less likely.  With ``y = +1`` for a geometry whose simulation
succeeds and ``y = -1`` for one that fails, the first term is the direct reward
optimisation objective of DSO with rewards of +-1.

The second term keeps the fine-tuned velocity close to that of the frozen
pretrained model at the same noised input; at each time it is proportional to
the KL divergence between the Gaussian samplings of the two models.  It is what
keeps the push away from failed geometries bounded, so ``kl_weight`` has to
exceed 1.
"""

from __future__ import annotations

import torch


def sample_timesteps(mu: float, sigma: float, count: int, device: torch.device) -> torch.Tensor:
    """Logit-normal timesteps in (0, 1)."""
    return torch.sigmoid(mu + sigma * torch.randn(count, device=device))


def reward_weighted_loss(model: torch.nn.Module, reference: torch.nn.Module, x0: torch.Tensor,
                         cond: torch.Tensor, label: torch.Tensor, t: torch.Tensor,
                         kl_weight: float) -> tuple[torch.Tensor, dict[str, float]]:
    noise = torch.randn_like(x0)
    t_shape = t.view(-1, *([1] * (x0.ndim - 1)))
    x_t = (1 - t_shape) * x0 + t_shape * noise
    target = noise - x0

    prediction = model(x_t, t * 1000, cond)
    with torch.no_grad():
        reference_prediction = reference(x_t, t * 1000, cond)

    dims = tuple(range(1, x0.ndim))
    flow_matching = (prediction.float() - target).pow(2).mean(dim=dims)
    kl = (prediction.float() - reference_prediction.float()).pow(2).mean(dim=dims)
    fm_term = (label * flow_matching).mean()
    kl_term = kl.mean()
    loss = fm_term + float(kl_weight) * kl_term

    with torch.no_grad():
        reference_fm = (reference_prediction.float() - target).pow(2).mean(dim=dims)
        shift = flow_matching - reference_fm
        positive, negative = label > 0, label < 0
        parts = {
            "loss": float(loss),
            "fm": float(fm_term),
            "kl": float(kl_term),
            # change in flow-matching loss versus the pretrained model: should
            # fall on geometries labelled +1 and rise on those labelled -1
            "fm_shift_positive": float(shift[positive].mean()) if positive.any() else 0.0,
            "fm_shift_negative": float(shift[negative].mean()) if negative.any() else 0.0,
        }
    return loss, parts
