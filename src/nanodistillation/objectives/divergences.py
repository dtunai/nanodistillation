"""The divergence between two categorical distributions, over a whole vocabulary or over a few of its tokens."""

from __future__ import annotations

import math

import torch


def _weighted(log_weight: torch.Tensor, log_num: torch.Tensor, log_den: torch.Tensor) -> torch.Tensor:
    """`exp(log_weight) * (log_num - log_den)` for each entry, as `torch.nan_to_num` leaves it: 0 where it is not a
    number, which is where the weight is 0 and the ratio is not finite (0 log 0 = 0), and the largest finite number
    where it is infinite. Such an entry is held constant: its gradient is 0, where autograd on the plain product
    gives NaN for the whole row."""
    weight, diff = log_weight.exp(), log_num - log_den
    weight = torch.where(torch.isfinite(weight), weight, torch.zeros_like(weight))
    term = weight * torch.where(torch.isfinite(diff), diff, torch.zeros_like(diff))
    return torch.where((weight > 0) & (diff == math.inf), torch.full_like(term, torch.finfo(term.dtype).max), term)


def _plain(log_weight: torch.Tensor, log_num: torch.Tensor, log_den: torch.Tensor) -> torch.Tensor:
    """`exp(log_weight) * (log_num - log_den)`, for log-probabilities that are all finite."""
    return log_weight.exp() * (log_num - log_den)


def divergence(
    student_log_probs: torch.Tensor, teacher_log_probs: torch.Tensor, alpha: float, pointwise_clip: float | None = None
) -> torch.Tensor:
    """Divergence between two categorical distributions given as log-probabilities over the last axis.

    `pointwise_clip` caps each vocabulary entry's term before the sum, as on-policy self-distillation (OPSD) does to
    its forward KL: `sum_v min(q_v * (log q_v - log p_v), tau)`.

    Where a distribution gives a token no probability (a log-probability of minus infinity), that token's part of the
    sum is 0, and in the mixture the other distribution's part still counts. That needs the careful arithmetic of
    `_weighted`, which is used only when some log-probability is not finite.
    """
    careful = not (bool(torch.isfinite(student_log_probs).all()) and bool(torch.isfinite(teacher_log_probs).all()))
    part = _weighted if careful else _plain
    if alpha == 0.0:
        kl = part(teacher_log_probs, teacher_log_probs, student_log_probs)
    elif alpha == 1.0:
        kl = part(student_log_probs, student_log_probs, teacher_log_probs)
    else:
        a = torch.tensor(alpha, dtype=student_log_probs.dtype, device=student_log_probs.device)
        inside_s, inside_t = student_log_probs, teacher_log_probs
        if (
            careful
        ):  # a token that both exclude gets a stand-in of 0 inside the mixture: its gradient is then 0, not NaN
            both = (student_log_probs == -math.inf) & (teacher_log_probs == -math.inf)
            inside_s, inside_t = inside_s.masked_fill(both, 0.0), inside_t.masked_fill(both, 0.0)
        mixture = torch.logsumexp(torch.stack([inside_s + torch.log(1 - a), inside_t + torch.log(a)]), dim=0)
        kl_teacher = part(teacher_log_probs, teacher_log_probs, mixture)
        kl_student = part(student_log_probs, student_log_probs, mixture)
        kl = torch.lerp(kl_student, kl_teacher, alpha)
    if pointwise_clip is not None:
        kl = kl.clamp(max=pointwise_clip)
    return kl.sum(-1)


def add_tail_bucket(log_probs: torch.Tensor) -> torch.Tensor:
    """Append one category holding the probability mass outside a top-k support."""
    log_sum = torch.logsumexp(log_probs, dim=-1, keepdim=True)
    log_sum = torch.clamp(log_sum, max=-1e-7)
    return torch.cat([log_probs, torch.log(-torch.expm1(log_sum))], dim=-1)


def support_divergence(
    student_lp: torch.Tensor,
    teacher_lp: torch.Tensor,
    add_tail: bool,
    alpha: float,
    pointwise_clip: float | None = None,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Divergence on a few tokens of the vocabulary, given both models' log-probabilities `[..., K]` of them. With
    `add_tail` one more category holds each model's mass outside the K; without it both are renormalized on the K.

    `valid`: optional bool mask `[..., K]` marking real candidate slots; False entries are padding (kept at `-inf`,
    zero probability, excluded from renormalization and the tail bucket).

    A missing teacher log-probability on a valid slot (`-inf`, e.g. a sparse teacher that did not report a student
    top-k token) is floored at `log(1e-30)` so reverse KL stays finite. Finite student log-probabilities are never
    clamped, so gradients stay non-zero even on confident student errors (`log p < log(1e-30)`).
    """
    floor = math.log(1e-30)
    neg_inf = torch.full_like(teacher_lp, -math.inf)
    if valid is not None:
        any_valid = valid.any(dim=-1, keepdim=True)
        # On padded completion positions with no valid candidates, put a detached 0.0 in slot 0 so logsumexp never
        # sees an all-(-inf) row (whose backward is NaN) and no gradient leaks into student_lp.
        dummy = torch.zeros_like(valid)
        dummy[..., 0] = ~any_valid.squeeze(-1)
        zero = torch.zeros_like(student_lp)
        bad_student = valid & ~torch.isfinite(student_lp)
        safe_student = (
            torch.where(bad_student, torch.full_like(student_lp, floor), student_lp)
            if bad_student.any()
            else student_lp
        )
        student_lp = torch.where(valid, safe_student, torch.where(dummy, zero, neg_inf))
        teacher_lp = torch.where(valid, teacher_lp.clamp_min(floor), torch.where(dummy, zero, neg_inf))
    else:
        bad_student = ~torch.isfinite(student_lp)
        if bad_student.any():
            student_lp = torch.where(bad_student, torch.full_like(student_lp, floor), student_lp)
        teacher_lp = teacher_lp.clamp_min(floor)
    if add_tail:
        student_lp, teacher_lp = add_tail_bucket(student_lp), add_tail_bucket(teacher_lp)
    else:
        student_lp = student_lp - torch.logsumexp(student_lp, dim=-1, keepdim=True)
        teacher_lp = teacher_lp - torch.logsumexp(teacher_lp, dim=-1, keepdim=True)
    return divergence(student_lp, teacher_lp, alpha, pointwise_clip)


_on_support = support_divergence  # the name it had before it was public
