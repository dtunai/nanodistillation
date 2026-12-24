"""Objectives: how far the student is from the teacher at each completion token.

The functions keep the conventions of Hugging Face TRL (its `DistillationTrainer` and the helpers of its SDFT and SDPO
trainers), so that a number computed here means the same as there:

- `alpha = 0.0` is forward KL, KL(teacher || student); `alpha = 1.0` is reverse KL, KL(student || teacher); values in
  between are the generalized Jensen-Shannon divergence against the mixture `(1 - alpha) * student + alpha * teacher`.
- A top-k support either gets a tail bucket holding the left-over mass, or is renormalized.
- The sampled-token loss is the reverse KL estimated on the token the student realized.

Every function returns a loss per completion token, shape `[B, T]`, and leaves masking and averaging to `reduce`.

What runs over the whole vocabulary goes through `nanodistillation.kernels`: the divergence of the `full_logits` mode,
and the student's log-probabilities at a few tokens for the other modes. Those are C and CUDA kernels with PyTorch as
the fallback, and `divergence` below is the PyTorch code they must equal. `temperature` divides the logits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from . import kernels
from .signals import TeacherSignal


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


def divergence(student_log_probs: torch.Tensor, teacher_log_probs: torch.Tensor, alpha: float, pointwise_clip: float | None = None) -> torch.Tensor:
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
        if careful:  # a token that both exclude gets a stand-in of 0 inside the mixture: its gradient is then 0, not NaN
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


def _on_support(student_lp: torch.Tensor, teacher_lp: torch.Tensor, add_tail: bool, alpha: float, pointwise_clip: float | None = None) -> torch.Tensor:
    floor = math.log(1e-30)
    student_lp = student_lp.clamp_min(floor)
    teacher_lp = teacher_lp.clamp_min(floor)
    if add_tail:
        student_lp, teacher_lp = add_tail_bucket(student_lp), add_tail_bucket(teacher_lp)
    else:
        student_lp = student_lp - torch.logsumexp(student_lp, dim=-1, keepdim=True)
        teacher_lp = teacher_lp - torch.logsumexp(teacher_lp, dim=-1, keepdim=True)
    return divergence(student_lp, teacher_lp, alpha, pointwise_clip)


def full_logits_loss(student_logits: torch.Tensor, signal: TeacherSignal, alpha: float, pointwise_clip: float | None = None, temperature: float = 1.0) -> torch.Tensor:
    """Divergence over the whole vocabulary. Needs a local teacher."""
    if signal.logits is None:
        raise ValueError("full_logits needs the teacher's full logits, which a served teacher does not return")
    if signal.logits.shape[-1] != student_logits.shape[-1]:
        raise ValueError(f"teacher and student have different vocabulary sizes ({signal.logits.shape[-1]} and {student_logits.shape[-1]}); token-level distillation needs a shared vocabulary")
    return kernels.dense_divergence(student_logits, signal.logits, alpha, pointwise_clip, temperature)


def student_topk_loss(student_logits: torch.Tensor, signal: TeacherSignal, top_k: int, alpha: float, add_tail: bool, pointwise_clip: float | None = None, temperature: float = 1.0) -> torch.Tensor:
    """Divergence on the student's top-k tokens, with the teacher projected onto them (TRL's `topk_logits`).
    The top-k is taken on the logits, which order as the log-probabilities do."""
    ids = torch.topk(student_logits.detach(), k=min(top_k, student_logits.shape[-1]), dim=-1).indices
    student_lp = kernels.selected_logprob(student_logits, ids, temperature)
    return _on_support(student_lp, signal.logprobs_at(ids, temperature), add_tail, alpha, pointwise_clip)


def teacher_topk_loss(student_logits: torch.Tensor, signal: TeacherSignal, alpha: float, add_tail: bool, top_k: int | None = None, pointwise_clip: float | None = None, temperature: float = 1.0) -> torch.Tensor:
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
    return _on_support(torch.where(valid, student_logp, neg), torch.where(valid, lps, neg), add_tail, alpha, pointwise_clip)


def realized_logprob(logits: torch.Tensor, completion_ids: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Log-probability `[B, T]` of the realized tokens `[B, T]` under logits `[B, T, V]`."""
    return kernels.selected_logprob(logits, completion_ids.clamp_min(0).unsqueeze(-1), temperature).squeeze(-1)


def sampled_token_loss(student_logits: torch.Tensor, completion_ids: torch.Tensor, signal: TeacherSignal, rollout_logprobs: torch.Tensor | None = None, position_weights: torch.Tensor | None = None, advantage_clip: float | None = None, temperature: float = 1.0) -> torch.Tensor:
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
        raise ValueError(f"the teacher gave no log-probability for {int(missing.sum())} of {int(signal.mask.sum())} sampled tokens; the sampled-token loss needs every one (check that the server reports the realized token, and that teacher and student share a tokenizer)")
    student_logp = realized_logprob(student_logits, completion_ids, temperature)
    teacher_logp = torch.where(signal.mask, signal.actual_logprobs, torch.zeros_like(signal.actual_logprobs))
    behaviour = student_logp if rollout_logprobs is None else rollout_logprobs
    advantage = (teacher_logp - torch.where(signal.mask, behaviour, torch.zeros_like(behaviour))).detach()
    if advantage_clip is not None:
        advantage = advantage.clamp(-advantage_clip, advantage_clip)  # as multi-teacher on-policy distillation does, at 5
    if position_weights is not None:
        advantage = advantage * position_weights
    return -student_logp * advantage


def iw_opd_weights(advantages: torch.Tensor, mask: torch.Tensor, gamma: float = 0.5, epsilon: float = 1e-8) -> torch.Tensor:
    """Position weights of importance-weighted on-policy distillation (arXiv 2606.22600, as implemented in TRL):
    `1 + gamma * (1 - prefix / total)`, where `prefix` is the absolute teacher-student gap accumulated before a token.
    Early tokens weigh up to `1 + gamma`, tokens after a large drift weigh towards 1."""
    gap = torch.where(mask, advantages.abs(), torch.zeros_like(advantages))
    prefix = gap.cumsum(dim=1) - gap
    total = gap.sum(dim=1, keepdim=True).clamp_min(epsilon)
    return (1.0 + gamma * (1.0 - prefix / total)).detach()


def importance_clip(per_token_loss: torch.Tensor, student_logp: torch.Tensor, old_logp: torch.Tensor, clip: float) -> torch.Tensor:
    """Scale a per-token loss by the clipped ratio between the current policy and the one that sampled the token."""
    ratio = torch.exp((student_logp - old_logp).detach().clamp(-20.0, 20.0)).clamp(max=clip)
    return per_token_loss * ratio


def reduce(per_token: torch.Tensor, mask: torch.Tensor, skip_first: int = 0) -> torch.Tensor:
    """Mean over the real completion tokens of the batch, leaving out the first `skip_first` of each sequence."""
    mask = mask.clone()
    if skip_first:
        mask[:, :skip_first] = False
    return (per_token * mask).sum() / mask.sum().clamp_min(1)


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

    def per_token(self, student_logits: torch.Tensor, completion_ids: torch.Tensor, signal: TeacherSignal, rollout_logprobs: torch.Tensor | None = None) -> torch.Tensor:
        tau = self.temperature  # the kernels divide the logits by it, so no tempered copy of the logits is made here
        if self.mode == "sampled_token":
            weights = None
            if self.position_weighting == "iw_opd":
                behaviour = realized_logprob(student_logits.detach(), completion_ids, tau) if rollout_logprobs is None else rollout_logprobs
                gap = torch.where(signal.mask, signal.actual_logprobs - behaviour, torch.zeros_like(behaviour)).detach()
                weights = iw_opd_weights(gap, signal.mask, self.gamma, self.epsilon)
            loss = sampled_token_loss(student_logits, completion_ids, signal, rollout_logprobs, weights, self.advantage_clip, tau)
        elif self.mode == "student_topk":
            loss = student_topk_loss(student_logits, signal, self.top_k, self.alpha, self.add_tail, self.pointwise_clip, tau)
        elif self.mode == "teacher_topk":
            loss = teacher_topk_loss(student_logits, signal, self.alpha, self.add_tail, self.top_k, self.pointwise_clip, tau)
        else:
            loss = full_logits_loss(student_logits, signal, self.alpha, self.pointwise_clip, tau)
        if self.is_clip is not None and rollout_logprobs is not None:
            loss = importance_clip(loss, realized_logprob(student_logits.detach(), completion_ids, tau), rollout_logprobs, self.is_clip)
        return loss

    def __call__(self, student_logits, completion_ids, signal, rollout_logprobs=None) -> torch.Tensor:
        return reduce(self.per_token(student_logits, completion_ids, signal, rollout_logprobs), signal.mask, self.skip_first)
