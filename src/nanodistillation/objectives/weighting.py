"""What is applied to a per-token loss afterwards: position weights, the importance ratio, and the reduction to one
number.
"""

from __future__ import annotations

import torch


def iw_opd_weights(
    advantages: torch.Tensor, mask: torch.Tensor, gamma: float = 0.5, epsilon: float = 1e-8
) -> torch.Tensor:
    """Position weights of importance-weighted on-policy distillation (arXiv 2606.22600, as implemented in TRL):
    `1 + gamma * (1 - prefix / total)`, where `prefix` is the absolute teacher-student gap accumulated before a token.
    Early tokens weigh up to `1 + gamma`, tokens after a large drift weigh towards 1."""
    gap = torch.where(mask, advantages.abs(), torch.zeros_like(advantages))
    prefix = gap.cumsum(dim=1) - gap
    total = gap.sum(dim=1, keepdim=True).clamp_min(epsilon)
    return (1.0 + gamma * (1.0 - prefix / total)).detach()


def importance_clip(
    per_token_loss: torch.Tensor, student_logp: torch.Tensor, old_logp: torch.Tensor, clip: float
) -> torch.Tensor:
    """Scale a per-token loss by the clipped ratio between the current policy and the one that sampled the token."""
    ratio = torch.exp((student_logp - old_logp).detach().clamp(-20.0, 20.0)).clamp(max=clip)
    return per_token_loss * ratio


def reduce(per_token: torch.Tensor, mask: torch.Tensor, skip_first: int = 0) -> torch.Tensor:
    """Mean over the real completion tokens of the batch, leaving out the first `skip_first` of each sequence."""
    mask = mask.clone()
    if skip_first:
        mask[:, :skip_first] = False
    # `where`, not a product: a padded position may hold anything, and a number that is not finite times zero is not zero
    return torch.where(mask, per_token, torch.zeros_like(per_token)).sum() / mask.sum().clamp_min(1)
