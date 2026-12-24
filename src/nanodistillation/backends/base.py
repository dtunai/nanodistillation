"""The two things a method needs from a model that runs somewhere: samples and scores."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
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
    def sample(self, prompt_ids: list[list[int]], *, max_new_tokens: int = 128, temperature: float = 1.0, top_p: float = 1.0, top_k: int = 0, stop_token_ids: list[int] | None = None) -> Rollouts: ...


@runtime_checkable
class Scorer(Protocol):
    """Scores given completions under a model, without generating.

    `top_k` asks for the model's own top tokens at each position. `candidate_ids[i][t]` names tokens the caller wants
    scored at position t of sequence i, for objectives that work on the student's support. `dense` asks for full
    logits. A backend raises `NotImplementedError` for what it cannot return, and says so in `capabilities`.
    """

    capabilities: frozenset

    def score(self, prompt_ids: list[list[int]], completion_ids: list[list[int]], *, top_k: int = 0, candidate_ids: list[list[list[int]]] | None = None, dense: bool = False, temperature: float = 1.0) -> TeacherSignal: ...


class ServerError(RuntimeError):
    pass


def post_json(url: str, payload: dict, timeout: float = 240.0, headers: dict | None = None, retries: int = 3):
    """POST JSON and return the decoded answer. A dropped or refused connection is tried again, with a short wait;
    an answer with an error status is not."""
    data = json.dumps(payload).encode()
    for attempt in range(retries + 1):
        request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **(headers or {})}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode())
        except urllib.error.HTTPError as error:
            raise ServerError(f"{url} answered {error.code}: {error.read().decode(errors='replace')[:500]}") from error
        except (urllib.error.URLError, ConnectionError) as error:
            if attempt == retries:
                raise ServerError(f"{url} could not be reached: {getattr(error, 'reason', error)}") from error
            time.sleep(0.2 * (2 ** attempt))


def get_json(url: str, timeout: float = 30.0, headers: dict | None = None):
    request = urllib.request.Request(url, headers=headers or {}, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as error:
        raise ServerError(f"{url} answered {error.code}: {error.read().decode(errors='replace')[:500]}") from error
    except urllib.error.URLError as error:
        raise ServerError(f"{url} could not be reached: {error.reason}") from error
