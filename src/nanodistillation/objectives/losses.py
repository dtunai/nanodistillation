"""The four per-token losses: over the whole vocabulary, on the student's top-k tokens, on the teacher's top-k tokens,
and on the token the student realized.
"""

from __future__ import annotations

import math

import torch

from .. import kernels
from ..signals import TeacherSignal
from .divergences import _on_support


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
    return _on_support(student_lp, signal.logprobs_at(ids, temperature), add_tail, alpha, pointwise_clip)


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
    valid = ids >= 0
    student_logp = kernels.selected_logprob(student_logits, ids.clamp_min(0), temperature)
    neg = torch.full_like(lps, -math.inf)
    return _on_support(
        torch.where(valid, student_logp, neg), torch.where(valid, lps, neg), add_tail, alpha, pointwise_clip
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
    missing = signal.mask & ~torch.isfinite(signal.actual_logprobs)
    if missing.any():
        raise ValueError(
            f"the teacher gave no log-probability for {int(missing.sum())} of {int(signal.mask.sum())} sampled tokens; the sampled-token loss needs every one (check that the server reports the realized token, and that teacher and student share a tokenizer)"
        )
    student_logp = realized_logprob(student_logits, completion_ids, temperature)
    teacher_logp = torch.where(signal.mask, signal.actual_logprobs, torch.zeros_like(signal.actual_logprobs))
    behaviour = student_logp if rollout_logprobs is None else rollout_logprobs
    advantage = (teacher_logp - torch.where(signal.mask, behaviour, torch.zeros_like(behaviour))).detach()
    if advantage_clip is not None:
        advantage = advantage.clamp(
            -advantage_clip, advantage_clip
        )  # as multi-teacher on-policy distillation does, at 5
    if position_weights is not None:
        advantage = advantage * position_weights
    return -student_logp * advantage
