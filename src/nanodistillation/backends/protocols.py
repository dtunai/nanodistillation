"""The two things a method needs from a model that runs somewhere: samples and scores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ..signals import TeacherSignal


@dataclass
class Rollouts:
    """Completions sampled for a batch of prompts.

    `logprobs[i][t]` is the log-probability, under the policy that sampled it, of token `completion_ids[i][t]`; None
    when the backend did not report it.
    """

    prompt_ids: list[list[int]]
    completion_ids: list[list[int]]
    logprobs: list[list[float]] | None = None


@runtime_checkable
class Sampler(Protocol):
    def sample(
        self,
        prompt_ids: list[list[int]],
        *,
        max_new_tokens: int = 128,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        stop_token_ids: list[int] | None = None,
    ) -> Rollouts: ...


@runtime_checkable
class Scorer(Protocol):
    """Scores given completions under a model, without generating.

    `top_k` asks for the model's own top tokens at each position. `candidate_ids[i][t]` names tokens the caller wants
    scored at position t of sequence i, for objectives that work on the student's support. `dense` asks for full
    logits. A backend raises `NotImplementedError` for what it cannot return, and says so in `capabilities`.
    """

    capabilities: frozenset

    def score(
        self,
        prompt_ids: list[list[int]],
        completion_ids: list[list[int]],
        *,
        top_k: int = 0,
        candidate_ids: list[list[list[int]]] | None = None,
        dense: bool = False,
        temperature: float = 1.0,
    ) -> TeacherSignal: ...
