"""What a teacher says about a batch of completions, position by position.

Every on-policy distillation method needs the same thing from its teacher: for each token the student sampled, how
probable the teacher finds that token and its alternatives. A local teacher can give the whole vocabulary. A served
teacher gives a sparse slice: its top-k tokens, the realized token, or tokens the caller names. `TeacherSignal` holds
either, so that an objective does not need to know where the teacher runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from . import kernels


@dataclass
class TeacherSignal:
    """Teacher log-probabilities over the completion tokens of a batch.

    Shapes use B for sequences, T for completion positions (padded on the right), K for candidates per position and V
    for the vocabulary.

    Attributes:
        actual_logprobs: `[B, T]`, teacher log-probability of the token the student realized. `-inf` where unknown.
        mask: `[B, T]` bool, True at real completion positions.
        token_ids: `[B, T, K]` candidate token ids per position, `-1` where padded. None when only `logits` is given.
        logprobs: `[B, T, K]` teacher log-probabilities of `token_ids`, `-inf` where padded.
        logits: `[B, T, V]` full teacher logits, only when the teacher ran locally.
    """

    actual_logprobs: torch.Tensor
    mask: torch.Tensor
    token_ids: torch.Tensor | None = None
    logprobs: torch.Tensor | None = None
    logits: torch.Tensor | None = None

    @property
    def is_dense(self) -> bool:
        return self.logits is not None

    def to(self, device) -> TeacherSignal:
        move = lambda t: None if t is None else t.to(device)
        return TeacherSignal(
            move(self.actual_logprobs), move(self.mask), move(self.token_ids), move(self.logprobs), move(self.logits)
        )

    def logprobs_at(self, token_ids: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        """Teacher log-probabilities of arbitrary tokens `[B, T, K']`. Exact when dense, and then at `temperature`;
        otherwise looked up in the sparse slice as the teacher reported it, `-inf` for a token it did not report."""
        if self.logits is not None:
            return kernels.selected_logprob(self.logits, token_ids.clamp_min(0), temperature)
        if self.token_ids is None:
            raise ValueError("this signal holds only the realized token's log-probability")
        match = token_ids.unsqueeze(-1) == self.token_ids.unsqueeze(-2)  # [B, T, K', K]
        found = match.any(-1)
        picked = (
            torch.where(match, self.logprobs.unsqueeze(-2), torch.full_like(self.logprobs.unsqueeze(-2), -math.inf))
            .max(-1)
            .values
        )
        return torch.where(found, picked, torch.full_like(picked, -math.inf))

    @classmethod
    def from_logits(
        cls,
        logits: torch.Tensor,
        completion_ids: torch.Tensor,
        mask: torch.Tensor,
        keep_logits: bool = True,
        top_k: int | None = None,
    ) -> TeacherSignal:
        """Build a signal from a local teacher's logits at the completion positions."""
        actual = kernels.selected_logprob(logits, completion_ids.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        actual = torch.where(mask, actual, torch.full_like(actual, -math.inf))
        ids = lps = None
        if top_k:  # on the logits, which order as the log-probabilities do
            ids = torch.topk(logits, k=min(top_k, logits.shape[-1]), dim=-1).indices
            lps = kernels.selected_logprob(logits, ids)
        return cls(
            actual_logprobs=actual, mask=mask, token_ids=ids, logprobs=lps, logits=logits if keep_logits else None
        )

    @classmethod
    def from_lists(
        cls,
        token_ids: list[list[list[int]]],
        logprobs: list[list[list[float]]],
        actual_logprobs: list[list[float]],
        device=None,
    ) -> TeacherSignal:
        """Build a signal from what a server returned: per sequence, per completion position, a list of candidate
        token ids with their log-probabilities, and the log-probability of the realized token."""
        B = len(actual_logprobs)
        T = max((len(a) for a in actual_logprobs), default=0)
        K = max((len(pos) for seq in token_ids for pos in seq), default=0)
        ids = torch.full((B, T, max(K, 1)), -1, dtype=torch.long)
        lps = torch.full((B, T, max(K, 1)), -math.inf)
        actual = torch.full((B, T), -math.inf)
        mask = torch.zeros((B, T), dtype=torch.bool)
        for b in range(B):
            for t, value in enumerate(actual_logprobs[b]):
                mask[b, t] = True
                actual[b, t] = -math.inf if value is None or (isinstance(value, float) and math.isnan(value)) else value
                cand_ids, cand_lps = token_ids[b][t], logprobs[b][t]
                for k, (tid, lp) in enumerate(zip(cand_ids, cand_lps, strict=True)):
                    ids[b, t, k] = tid
                    lps[b, t, k] = -math.inf if lp is None or (isinstance(lp, float) and math.isnan(lp)) else lp
        signal = cls(actual_logprobs=actual, mask=mask, token_ids=ids if K else None, logprobs=lps if K else None)
        return signal.to(device) if device is not None else signal
