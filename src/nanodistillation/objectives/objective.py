"""`Objective`: one choice of loss, divergence, support and corrections, named the way TRL names its parts."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..signals import TeacherSignal
from .losses import (
    full_logits_loss,
    realized_logprob,
    realized_token_loss,
    sampled_token_loss,
    student_topk_loss,
    support_loss,
    teacher_topk_loss,
)
from .weighting import importance_clip, iw_opd_weights, reduce


@dataclass
class Objective:
    """A distillation objective, named the way TRL names its parts.

    mode: "sampled_token", "student_topk" (TRL's `topk_logits`), "teacher_topk" or "full_logits".
    alpha: 0.0 forward KL, 1.0 reverse KL, in between the generalized Jensen-Shannon divergence.
    top_k, add_tail: the support for the two top-k modes.
    position_weighting: "none" or "iw_opd" (sampled_token only), with `gamma` and `epsilon`.
    is_clip: clip for the importance ratio when rollout log-probabilities are known; None turns it off.
    advantage_clip: bound on the realized-token advantage `log p_teacher - log p_student` (sampled_token only).
    pointwise_clip: cap on each vocabulary entry's term of the divergence (the distribution modes).
    skip_first: completion tokens left out at the start of each sequence.
    temperature: applied to student and teacher logits before the divergence.
    """

    mode: str = "sampled_token"
    alpha: float = 1.0
    top_k: int | None = None
    add_tail: bool = True
    position_weighting: str = "none"
    gamma: float = 0.5
    epsilon: float = 1e-8
    is_clip: float | None = None
    advantage_clip: float | None = None
    pointwise_clip: float | None = None
    skip_first: int = 0
    temperature: float = 1.0

    def __post_init__(self):
        if self.mode not in {"sampled_token", "student_topk", "teacher_topk", "full_logits"}:
            raise ValueError(f"unknown mode {self.mode!r}")
        if self.mode == "sampled_token" and self.alpha != 1.0:
            raise ValueError("sampled_token estimates the reverse KL only: alpha must be 1.0")
        if self.mode == "student_topk" and not self.top_k:
            raise ValueError("student_topk needs top_k")
        if self.position_weighting not in {"none", "iw_opd"}:
            raise ValueError(f"unknown position_weighting {self.position_weighting!r}")
        if self.position_weighting == "iw_opd" and self.mode != "sampled_token":
            raise ValueError("iw_opd weights apply to the sampled_token mode")
        if self.advantage_clip is not None and self.mode != "sampled_token":
            raise ValueError("advantage_clip applies to the sampled_token mode")
        if self.pointwise_clip is not None and self.mode == "sampled_token":
            raise ValueError("pointwise_clip applies to the modes that compare distributions")

    def needs(self) -> dict:
        """What this objective asks of a teacher, so a backend can fetch no more than that."""
        return {
            "sampled_token": {"actual": True},
            "teacher_topk": {"actual": True, "top_k": self.top_k or 20},
            "student_topk": {"actual": True, "candidates": "student_topk", "top_k": self.top_k},
            "full_logits": {"actual": True, "dense": True},
        }[self.mode]

    def per_token(
        self,
        student_logits: torch.Tensor,
        completion_ids: torch.Tensor,
        signal: TeacherSignal,
        rollout_logprobs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tau = self.temperature  # the kernels divide the logits by it, so no tempered copy of the logits is made here
        if self.mode == "sampled_token":
            # With importance clipping, `rollout_logprobs` is the stale behaviour policy pi_old for the IS ratio
            # clip(pi_theta / pi_old), while the reverse-KL advantage must compare against the current student
            # pi_theta so that the fixed point is exact pi_theta == pi_teacher (matching TRL's SDPOTrainer).
            advantage_rollout = None if self.is_clip is not None else rollout_logprobs
            weights = None
            if self.position_weighting == "iw_opd":
                behaviour = (
                    realized_logprob(student_logits.detach(), completion_ids, tau)
                    if advantage_rollout is None
                    else advantage_rollout
                )
                gap = torch.where(signal.mask, signal.actual_logprobs - behaviour, torch.zeros_like(behaviour)).detach()
                weights = iw_opd_weights(gap, signal.mask, self.gamma, self.epsilon)
            loss = sampled_token_loss(
                student_logits, completion_ids, signal, advantage_rollout, weights, self.advantage_clip, tau
            )
        elif self.mode == "student_topk":
            loss = student_topk_loss(
                student_logits, signal, self.top_k, self.alpha, self.add_tail, self.pointwise_clip, tau
            )
        elif self.mode == "teacher_topk":
            loss = teacher_topk_loss(
                student_logits, signal, self.alpha, self.add_tail, self.top_k, self.pointwise_clip, tau
            )
        else:
            loss = full_logits_loss(student_logits, signal, self.alpha, self.pointwise_clip, tau)
        if self.is_clip is not None and rollout_logprobs is not None:
            loss = importance_clip(
                loss, realized_logprob(student_logits.detach(), completion_ids, tau), rollout_logprobs, self.is_clip
            )
        return loss

    def support_ids(self, signal: TeacherSignal) -> torch.Tensor:
        """For `teacher_topk`: the tokens `[B, T, K]` the divergence is taken on, as the teacher reported them."""
        if signal.token_ids is None:
            raise ValueError("teacher_topk needs the teacher's top tokens")
        return signal.token_ids[..., : self.top_k] if self.top_k else signal.token_ids

    def per_token_on_logprobs(
        self,
        realized_logp: torch.Tensor,
        signal: TeacherSignal,
        support_ids: torch.Tensor | None = None,
        support_logp: torch.Tensor | None = None,
        rollout_logprobs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The loss per token from the student's log-probabilities instead of its logits, for a student whose logits
        stay on a server (a Tinker training client, for example).

        realized_logp: `[B, T]`, the student's log-probability of each realized token.
        support_ids, support_logp: `[B, T, K]`, for the two top-k modes: the tokens the divergence is taken on (the
            teacher's for `teacher_topk`, see `support_ids`; the student's own for `student_topk`; -1 is padding) and
            the student's log-probabilities of them.

        It is `per_token` on the same numbers. `full_logits` cannot be computed this way, and neither can a
        temperature other than 1, which needs the logits.
        """
        if self.temperature != 1.0:
            raise NotImplementedError(
                "a temperature other than 1 needs the student's logits, not its log-probabilities"
            )
        if self.mode == "full_logits":
            raise NotImplementedError("full_logits needs the student's logits over the whole vocabulary")
        if self.mode == "sampled_token":
            advantage_rollout = None if self.is_clip is not None else rollout_logprobs
            weights = None
            if self.position_weighting == "iw_opd":
                behaviour = realized_logp.detach() if advantage_rollout is None else advantage_rollout
                gap = torch.where(signal.mask, signal.actual_logprobs - behaviour, torch.zeros_like(behaviour)).detach()
                weights = iw_opd_weights(gap, signal.mask, self.gamma, self.epsilon)
            loss = realized_token_loss(realized_logp, signal, advantage_rollout, weights, self.advantage_clip)
        else:
            if support_ids is None or support_logp is None:
                raise ValueError(
                    f"{self.mode} needs the tokens of its support and the student's log-probabilities of them"
                )
            teacher_lp = signal.logprobs_at(support_ids)
            loss = support_loss(
                support_logp, teacher_lp, support_ids, signal.mask, self.alpha, self.add_tail, self.pointwise_clip
            )
        if self.is_clip is not None and rollout_logprobs is not None:
            loss = importance_clip(loss, realized_logp.detach(), rollout_logprobs, self.is_clip)
        return loss

    def __call__(self, student_logits, completion_ids, signal, rollout_logprobs=None) -> torch.Tensor:
        return reduce(
            self.per_token(student_logits, completion_ids, signal, rollout_logprobs), signal.mask, self.skip_first
        )
