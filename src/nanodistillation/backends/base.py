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


PROBES = ("Hello, world!", " The quick brown fox, 1234567890.", "def f(x):\n    return x ** 2\n", "naïve café, 東京, Привет, 🙂", "<think>\n\n</think>")


def check_tokenizer(server, tokenizer, texts=None) -> None:
    """Raise `ValueError` when a served model turns text into other token ids than `tokenizer` does.

    Teacher and student exchange token ids, so with two tokenizers a teacher scores other text than the student wrote,
    and nothing else would say so. The texts compared are a few fixed strings and the tokenizer's special tokens, or
    `texts`. Equal ids on them are evidence of one tokenizer, not proof. `server` is anything with `tokenize(text)`.
    """
    for text in [*PROBES, *tokenizer.all_special_tokens] if texts is None else texts:
        ours, theirs = list(tokenizer(text, add_special_tokens=False)["input_ids"]), server.tokenize(text)
        if ours != theirs:
            raise ValueError(f"the served model and the student's tokenizer disagree on {text!r}: {theirs[:12]} against {ours[:12]}; token-level distillation needs one tokenizer")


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
