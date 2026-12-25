"""A model behind the Tinker API of Thinking Machines Lab, as a sampler and as a scorer.

`TinkerModel` wraps a Tinker `SamplingClient`: the student's own (from a training client), or a teacher's (a base
model, or saved weights). The calls and shapes are those of the Tinker SDK's documentation, read on 25 December 2026
for tinker 0.43.0:

- `SamplingClient.sample(prompt, num_samples, sampling_params, include_prompt_logprobs=False, topk_prompt_logprobs=0,
  topk_sample_logprobs=0, target_prompt_logprobs=None, ...)` returns a future of a `SampleResponse`.
- A `SampleResponse` has `sequences`, each with `tokens`, `logprobs` and `topk_logprobs`; `prompt_logprobs`, one per
  prompt token and None for the first; `topk_prompt_logprobs`, per prompt position a list of `(token_id, logprob)`;
  and `target_prompt_logprobs`, a tensor of the shape of the request's.
- `target_prompt_logprobs` names tokens to score: an int64 tensor `[len(prompt) - 1, K]` whose row i is scored at
  prompt position i + 1, with -1 in the cells that are not needed. That is what lets a teacher on Tinker be projected
  onto the student's own top tokens.
- `SamplingClient.compute_logprobs(prompt)` returns a future of a list, one log-probability per prompt token.

Scoring sends prompt plus completion as the prompt, as Tinker's own cookbook does for on-policy distillation. It is
at temperature 1: a request for another temperature is refused.

Whether the log-probabilities Tinker reports for sampled tokens are the model's own or those after the temperature
is not stated in the documentation read. `raw_sample_logprobs` is therefore False unless the caller says otherwise,
and the step then uses them only for plain sampling at temperature 1, where the two are the same number.

The tests run this client against `nanodistillation.testing.fake_tinker`, which follows the shapes above.
"""

from __future__ import annotations

import math

import torch

from ..signals import TeacherSignal
from .protocols import Rollouts


def import_tinker():
    try:
        import tinker
    except ImportError as error:
        raise ImportError(
            "the Tinker backend needs the tinker package: pip install 'nanodistillation[tinker]'"
        ) from error
    return tinker


def sdk_type(sdk, name: str):
    """A class of the SDK by name, from the package itself or from its `types` module."""
    found = getattr(sdk, name, None)
    return found if found is not None else getattr(sdk.types, name)


def wait(value):
    """The result of a Tinker future; anything else as it is."""
    return value.result() if callable(getattr(value, "result", None)) else value


def _read(owner, name: str):
    """A field of a response that the documentation writes once as an attribute and once as a method."""
    value = getattr(owner, name, None)
    return value() if callable(value) else value


def _number(value) -> float:
    return -math.inf if value is None or (isinstance(value, float) and math.isnan(value)) else float(value)


class TinkerModel:
    """A Tinker sampling client as a `Sampler` and a `Scorer`.

    sampling_client: a `tinker.SamplingClient`.
    sdk: the `tinker` module; imported when left out.
    sample_top_k: ask for the model's k most probable tokens at every sampled position, and report them in
        `Rollouts.top_ids`. A student sampled this way can be trained with an objective on its own top tokens.
    raw_sample_logprobs: say True when the sampled tokens' log-probabilities are the model's own, before temperature.
    """

    capabilities = frozenset({"sample", "score", "top_k", "candidates", "rollout_logprobs"})

    def __init__(self, sampling_client, *, sdk=None, sample_top_k: int = 0, raw_sample_logprobs: bool = False):
        self.client = sampling_client
        self.sdk = sdk if sdk is not None else import_tinker()
        self.sample_top_k = int(sample_top_k)
        self.raw_sample_logprobs = raw_sample_logprobs
        self._tokenizer = None

    def _input(self, tokens):
        return sdk_type(self.sdk, "ModelInput").from_ints(tokens=[int(t) for t in tokens])

    def sample(
        self, prompt_ids, *, max_new_tokens=128, temperature=1.0, top_p=1.0, top_k=0, stop_token_ids=None
    ) -> Rollouts:
        params = sdk_type(self.sdk, "SamplingParams")(
            max_tokens=int(max_new_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k) if top_k else -1,
            stop=[int(t) for t in stop_token_ids] if stop_token_ids else None,
        )
        extra = {"topk_sample_logprobs": self.sample_top_k} if self.sample_top_k else {}
        futures = [
            self.client.sample(prompt=self._input(prompt), num_samples=1, sampling_params=params, **extra)
            for prompt in prompt_ids
        ]
        completions, logprobs, top_ids = [], [], []
        for future in futures:  # all are queued before the first is waited for
            sequence = wait(future).sequences[0]
            tokens = [int(t) for t in _read(sequence, "tokens")]
            reported = _read(sequence, "logprobs")
            completions.append(tokens)
            logprobs.append(None if reported is None else [_number(v) for v in reported][: len(tokens)])
            tops = _read(sequence, "topk_logprobs") if self.sample_top_k else None
            top_ids.append(
                None if tops is None else [[int(t) for t, _ in entry or []] for entry in tops][: len(tokens)]
            )
        return Rollouts(
            [list(p) for p in prompt_ids],
            completions,
            None if any(lp is None for lp in logprobs) else logprobs,
            logprobs_are_raw=self.raw_sample_logprobs,
            top_ids=None if any(t is None for t in top_ids) else top_ids,
        )

    def score(
        self, prompt_ids, completion_ids, *, top_k=0, candidate_ids=None, dense=False, temperature=1.0
    ) -> TeacherSignal:
        if dense:
            raise NotImplementedError(
                "a Tinker sampling client returns log-probabilities of chosen tokens, not full logits"
            )
        if temperature != 1.0:
            raise NotImplementedError(
                "a Tinker sampling client is scored at temperature 1 only; use an objective at temperature 1, or a teacher in this process"
            )
        params = sdk_type(self.sdk, "SamplingParams")(max_tokens=1, temperature=1.0)
        tensor_data = sdk_type(self.sdk, "TensorData")

        def ask(index):
            prompt, completion = list(prompt_ids[index]), list(completion_ids[index])
            if not prompt:
                raise ValueError("a prompt needs at least one token")
            sequence = self._input(prompt + completion)
            named = candidate_ids[index] if candidate_ids is not None else None
            if not top_k and not (named and any(named)):
                return self.client.compute_logprobs(sequence), None
            extra = {}
            if named and any(named):
                table = torch.full(
                    (len(prompt) + len(completion) - 1, max(len(row) for row in named)), -1, dtype=torch.long
                )
                for t, row in enumerate(named):  # row i of the table is scored at position i + 1 of the sequence
                    table[len(prompt) - 1 + t, : len(row)] = torch.tensor(row, dtype=torch.long)
                extra["target_prompt_logprobs"] = tensor_data.from_torch(table)
            future = self.client.sample(
                prompt=sequence,
                num_samples=1,
                sampling_params=params,
                include_prompt_logprobs=True,
                topk_prompt_logprobs=int(top_k),
                **extra,
            )
            return future, named

        ids, lps, actual = [], [], []
        for index, (future, named) in enumerate([ask(i) for i in range(len(prompt_ids))]):
            answer = wait(future)
            start, n = len(prompt_ids[index]), len(completion_ids[index])
            seq_ids, seq_lps = [[] for _ in range(n)], [[] for _ in range(n)]
            if isinstance(answer, (list, tuple)):  # compute_logprobs: one value per token of the sequence
                per_token = list(answer)
            else:
                per_token = list(_read(answer, "prompt_logprobs") or [])
                tops = _read(answer, "topk_prompt_logprobs") if top_k else None
                for t, entry in enumerate((tops or [])[start : start + n]):
                    for token, value in entry or []:
                        seq_ids[t].append(int(token))
                        seq_lps[t].append(_number(value))
                table = extra_table(answer) if named is not None else None
                if table is not None:
                    for t, row in enumerate(named):
                        for column, token in enumerate(row):
                            if int(token) not in seq_ids[t]:
                                seq_ids[t].append(int(token))
                                seq_lps[t].append(_number(float(table[start - 1 + t, column])))
            actual.append([_number(v) for v in per_token[start : start + n]])
            ids.append(seq_ids), lps.append(seq_lps)
        return TeacherSignal.from_lists(ids, lps, actual)

    def tokenize(self, text: str) -> list[int]:
        """The model's token ids for a text, without added special tokens, from the tokenizer Tinker gives for it."""
        if self._tokenizer is None:
            self._tokenizer = self.client.get_tokenizer()
        return [int(t) for t in self._tokenizer(text, add_special_tokens=False)["input_ids"]]


def extra_table(answer):
    """The log-probabilities of the tokens the request named, as a tensor `[len(prompt) - 1, K]`, or None."""
    table = _read(answer, "target_prompt_logprobs")
    if table is None:
        return None
    return table.to_torch() if hasattr(table, "to_torch") else torch.as_tensor(table)
