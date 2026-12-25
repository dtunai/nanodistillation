"""The four per-token losses: over the whole vocabulary, on the student's top-k tokens, on the teacher's top-k tokens,
and on the token the student realized.
"""

from __future__ import annotations

import math

import torch

from .. import kernels
from ..signals import TeacherSignal
from .divergences import support_divergence


def full_logits_loss(
    student_logits: torch.Tensor,
    signal: TeacherSignal,
    alpha: float,
    pointwise_clip: float | None = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Divergence over the whole vocabulary. Needs a local teacher."""
    if signal.logits is None:
        raise ValueError("full_logits needs the teacher's full logits, which a served teacher does not return")
    if signal.logits.shape[-1] != student_logits.shape[-1]:
        raise ValueError(
            f"teacher and student have different vocabulary sizes ({signal.logits.shape[-1]} and {student_logits.shape[-1]}); token-level distillation needs a shared vocabulary"
        )
    return kernels.dense_divergence(student_logits, signal.logits, alpha, pointwise_clip, temperature)


def student_topk_loss(
    student_logits: torch.Tensor,
    signal: TeacherSignal,
    top_k: int,
    alpha: float,
    add_tail: bool,
    pointwise_clip: float | None = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Divergence on the student's top-k tokens, with the teacher projected onto them (TRL's `topk_logits`).
    The top-k is taken on the logits, which order as the log-probabilities do."""
    ids = torch.topk(student_logits.detach(), k=min(top_k, student_logits.shape[-1]), dim=-1).indices
    student_lp = kernels.selected_logprob(student_logits, ids, temperature)
    return support_divergence(student_lp, signal.logprobs_at(ids, temperature), add_tail, alpha, pointwise_clip)


def teacher_topk_loss(
    student_logits: torch.Tensor,
    signal: TeacherSignal,
    alpha: float,
    add_tail: bool,
    top_k: int | None = None,
    pointwise_clip: float | None = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Divergence on the teacher's reported tokens, with the student projected onto them. This is what a served
    teacher allows: it returns its own top-k and nothing else."""
    if signal.token_ids is None:
        if signal.logits is None:
            raise ValueError("teacher_topk needs the teacher's top tokens")
        ids = torch.topk(signal.logits, k=min(top_k or 20, signal.logits.shape[-1]), dim=-1).indices
        lps = kernels.selected_logprob(signal.logits, ids, temperature)
    else:
        ids, lps = signal.token_ids, signal.logprobs
        if top_k:
            ids, lps = ids[..., :top_k], lps[..., :top_k]
    student_logp = kernels.selected_logprob(student_logits, ids.clamp_min(0), temperature)
    return support_loss(student_logp, lps, ids, signal.mask, alpha, add_tail, pointwise_clip)


def support_loss(
    student_lp: torch.Tensor,
    teacher_lp: torch.Tensor,
    ids: torch.Tensor,
    mask: torch.Tensor,
    alpha: float,
    add_tail: bool,
    pointwise_clip: float | None = None,
) -> torch.Tensor:
    """Divergence `[B, T]` on the tokens `ids [B, T, K]`, given both models' log-probabilities of them. An id of -1
    is padding and counts for neither model. A real position (`mask`) without a single token is an error: it means
    the teacher reported nothing there, and the loss at that position would be zero without saying so."""
    valid = ids >= 0
    empty = mask & ~valid.any(-1)
    if empty.any():
        raise ValueError(
            f"the teacher reported no tokens at {int(empty.sum())} of {int(mask.sum())} completion positions; a loss on its top tokens needs them at every one (check the server's answer, and that the sequence fits its context)"
        )
    neg = torch.full_like(teacher_lp, -math.inf)
    return support_divergence(
        torch.where(valid, student_lp, neg), torch.where(valid, teacher_lp, neg), add_tail, alpha, pointwise_clip
    )


def realized_logprob(logits: torch.Tensor, completion_ids: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Log-probability `[B, T]` of the realized tokens `[B, T]` under logits `[B, T, V]`."""
    return kernels.selected_logprob(logits, completion_ids.clamp_min(0).unsqueeze(-1), temperature).squeeze(-1)


def sampled_token_loss(
    student_logits: torch.Tensor,
    completion_ids: torch.Tensor,
    signal: TeacherSignal,
    rollout_logprobs: torch.Tensor | None = None,
    position_weights: torch.Tensor | None = None,
    advantage_clip: float | None = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Reverse KL on the realized token: `(log p_student - log p_teacher).detach() * log p_student`.

    Its gradient is the score-function estimate of the reverse-KL gradient, which is also a policy gradient with the
    per-token reward `log p_teacher - log p_student`. With `rollout_logprobs`, the reward uses the log-probabilities
    recorded when the tokens were sampled, as TRL's IW-OPD does. Those must be the model's own log-probabilities, at
    the temperature of the teacher's: with tempered ones the loss does not vanish when student and teacher agree.

    Every real token needs a teacher log-probability. A missing one is an error, as in TRL: it means the server did
    not report the sampled token, and a loss computed around it would be wrong without saying so.
    """
    student_logp = realized_logprob(student_logits, completion_ids, temperature)
    return realized_token_loss(student_logp, signal, rollout_logprobs, position_weights, advantage_clip)


def realized_token_loss(
    student_logp: torch.Tensor,
    signal: TeacherSignal,
    rollout_logprobs: torch.Tensor | None = None,
    position_weights: torch.Tensor | None = None,
    advantage_clip: float | None = None,
) -> torch.Tensor:
    """`sampled_token_loss`, given the student's log-probability `[B, T]` of each realized token instead of its
    logits: what a student whose logits stay on a server can still provide."""
    behaviour = student_logp if rollout_logprobs is None else rollout_logprobs
    return -student_logp * realized_token_advantage(behaviour, signal, position_weights, advantage_clip)


def realized_token_advantage(
    behaviour_logp: torch.Tensor,
    signal: TeacherSignal,
    position_weights: torch.Tensor | None = None,
    advantage_clip: float | None = None,
) -> torch.Tensor:
    """The per-token reward of the sampled-token loss, `log p_teacher - log p_student` on the realized token, held
    constant: clipped, then weighted by position. `behaviour_logp` is the student's log-probability of the token."""
    missing = signal.mask & ~torch.isfinite(signal.actual_logprobs)
    if missing.any():
        raise ValueError(
            f"the teacher gave no log-probability for {int(missing.sum())} of {int(signal.mask.sum())} sampled tokens; the sampled-token loss needs every one (check that the server reports the realized token, and that teacher and student share a tokenizer)"
        )
    teacher_logp = torch.where(signal.mask, signal.actual_logprobs, torch.zeros_like(signal.actual_logprobs))
    advantage = (teacher_logp - torch.where(signal.mask, behaviour_logp, torch.zeros_like(behaviour_logp))).detach()
    if advantage_clip is not None:
        advantage = advantage.clamp(
            -advantage_clip, advantage_clip
        )  # as multi-teacher on-policy distillation does, at 5
    if position_weights is not None:
        advantage = advantage * position_weights
    return advantage
