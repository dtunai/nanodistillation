"""A stand-in for the parts of the Tinker SDK this library uses, answered by a model in this process.

It exists so that the Tinker backend and the Tinker training step can be tested, and tried on a laptop, without the
service. It is not the SDK, and it is only as right as the documentation it was written from (tinker 0.43.0, read
25 December 2026): the names, the argument names and the shapes are those of that documentation, and the three
built-in losses are its formulas. Pass this module wherever this library takes `sdk=`.

    from nanodistillation.testing import fake_tinker
    training = fake_tinker.TrainingClient(model, tokenizer)
    sampling = training.save_weights_and_get_sampling_client()

What it does not imitate: accounts, queues, checkpoints, model names, images, and the server's limits.
"""

from __future__ import annotations

import copy
import sys
from dataclasses import dataclass, field

import torch

from ..backends.local import LocalModel, eval_mode

types = sys.modules[__name__]  # the SDK keeps its classes in `tinker.types` as well


class APIFuture:
    """What every call of the SDK returns: the result, or the error, when it is asked for."""

    def __init__(self, compute):
        try:
            self._value, self._error = compute(), None
        except Exception as error:  # raised at `result()`, as a failed request is
            self._value, self._error = None, error

    def result(self):
        if self._error is not None:
            raise self._error
        return self._value


class ModelInput:
    def __init__(self, tokens):
        self._tokens = [int(t) for t in tokens]

    @classmethod
    def from_ints(cls, tokens):
        return cls(tokens)

    @classmethod
    def empty(cls):
        return cls([])

    def to_ints(self) -> list[int]:
        return list(self._tokens)

    def append_int(self, token: int) -> ModelInput:
        return ModelInput([*self._tokens, int(token)])

    @property
    def length(self) -> int:
        return len(self._tokens)


class TensorData:
    def __init__(self, tensor: torch.Tensor):
        self._tensor = tensor.detach().clone()

    @classmethod
    def from_torch(cls, tensor: torch.Tensor) -> TensorData:
        return cls(tensor)

    def to_torch(self, pad_value=0) -> torch.Tensor:
        return self._tensor.clone()

    @property
    def data(self) -> list:
        return self._tensor.flatten().tolist()

    @property
    def shape(self) -> list[int]:
        return list(self._tensor.shape)


@dataclass
class Datum:
    model_input: ModelInput
    loss_fn_inputs: dict


@dataclass
class SamplingParams:
    max_tokens: int | None = None
    seed: int | None = None
    stop: object = None
    temperature: float = 1.0
    top_k: int = -1
    top_p: float = 1.0


@dataclass
class AdamParams:
    learning_rate: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-12
    weight_decay: float = 0.0
    grad_clip_norm: float = 0.0


@dataclass
class SampledSequence:
    tokens: list[int]
    logprobs: list[float] | None = None
    topk_logprobs: list | None = None
    stop_reason: str = "length"


@dataclass
class SampleResponse:
    sequences: list[SampledSequence]
    prompt_logprobs: list | None = None
    topk_prompt_logprobs: list | None = None
    target_prompt_logprobs: TensorData | None = None


@dataclass
class ForwardBackwardOutput:
    loss_fn_output_type: str
    loss_fn_outputs: list[dict]
    metrics: dict = field(default_factory=dict)


def _as_tensor(value) -> torch.Tensor:
    if isinstance(value, TensorData):
        return value.to_torch()
    return value.detach().clone() if isinstance(value, torch.Tensor) else torch.tensor(value)


def _position_logprobs(model, tokens: list[int], grad: bool = False) -> torch.Tensor:
    """`[len(tokens), V]`: row i is the model's distribution over what follows the first i + 1 tokens."""
    device = next(model.parameters()).device
    ids = torch.tensor([tokens], device=device)
    with eval_mode(model), torch.set_grad_enabled(grad):
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0].float()
    return torch.log_softmax(logits, dim=-1)


class SamplingClient:
    """Sampling and scoring from fixed weights.

    tempered_sample_logprobs: report sampled tokens' log-probabilities after the temperature, not the model's own.
    """

    def __init__(
        self, model, tokenizer=None, pad_token_id: int = 0, eos_token_id=None, tempered_sample_logprobs: bool = True
    ):
        self.model, self.tokenizer = model, tokenizer
        self.local = LocalModel(model, pad_token_id, eos_token_id)
        self.tempered_sample_logprobs = tempered_sample_logprobs
        self.calls: list[tuple[str, dict]] = []

    def get_tokenizer(self):
        return self.tokenizer

    def compute_logprobs(self, prompt: ModelInput, prompt_logprobs_last_n: int | None = None) -> APIFuture:
        self.calls.append(("compute_logprobs", {"length": prompt.length}))
        return APIFuture(lambda: self._prompt_logprobs(prompt.to_ints()))

    def _prompt_logprobs(self, tokens: list[int]) -> list:
        logp = _position_logprobs(self.model, tokens)
        return [None] + [float(logp[i - 1, tokens[i]]) for i in range(1, len(tokens))]

    def sample(
        self,
        prompt: ModelInput,
        num_samples: int,
        sampling_params: SamplingParams,
        include_prompt_logprobs: bool = False,
        topk_prompt_logprobs: int = 0,
        topk_sample_logprobs: int = 0,
        target_prompt_logprobs: TensorData | None = None,
        prompt_alt_tokens_k: int = 0,
        prompt_logprobs_last_n: int | None = None,
    ) -> APIFuture:
        self.calls.append(
            (
                "sample",
                {
                    "length": prompt.length,
                    "max_tokens": sampling_params.max_tokens,
                    "include_prompt_logprobs": include_prompt_logprobs,
                    "topk_prompt_logprobs": topk_prompt_logprobs,
                    "topk_sample_logprobs": topk_sample_logprobs,
                    "named": target_prompt_logprobs is not None,
                },
            )
        )

        def run():
            tokens, params = prompt.to_ints(), sampling_params
            response = SampleResponse(sequences=[])
            for _ in range(num_samples):
                stops = params.stop if params.stop is not None else self.local.eos_token_ids
                drawn = self.local.sample(
                    [tokens],
                    max_new_tokens=params.max_tokens or 16,
                    temperature=params.temperature,
                    top_p=params.top_p,
                    top_k=0 if params.top_k in (None, -1) else params.top_k,
                    stop_token_ids=list(stops),
                )
                completion, reported = drawn.completion_ids[0], drawn.logprobs[0]
                logp = _position_logprobs(self.model, tokens + completion)
                rows = [logp[len(tokens) - 1 + j] for j in range(len(completion))]
                if self.tempered_sample_logprobs:
                    reported = [
                        float(torch.log_softmax(row / params.temperature, -1)[t])
                        for row, t in zip(rows, completion, strict=True)
                    ]
                tops = None
                if topk_sample_logprobs:
                    tops = [
                        [
                            (int(t), float(v))
                            for v, t in zip(*torch.topk(row, min(topk_sample_logprobs, row.numel())), strict=True)
                        ]
                        for row in rows
                    ]
                response.sequences.append(SampledSequence(completion, reported, tops))
            if include_prompt_logprobs or topk_prompt_logprobs:
                logp = _position_logprobs(self.model, tokens)
                response.prompt_logprobs = [None] + [float(logp[i - 1, tokens[i]]) for i in range(1, len(tokens))]
                if topk_prompt_logprobs:
                    k = min(topk_prompt_logprobs, logp.shape[-1])
                    response.topk_prompt_logprobs = [None] + [
                        [(int(t), float(v)) for v, t in zip(*torch.topk(logp[i - 1], k), strict=True)]
                        for i in range(1, len(tokens))
                    ]
            if target_prompt_logprobs is not None:
                named = target_prompt_logprobs.to_torch()
                if named.dim() != 2 or named.shape[0] != len(tokens) - 1:
                    raise ValueError(f"target_prompt_logprobs needs {len(tokens) - 1} rows, got {tuple(named.shape)}")
                if not bool((named >= 0).any()):
                    raise ValueError("target_prompt_logprobs needs at least one token id")
                logp = _position_logprobs(self.model, tokens)
                values = logp[: len(tokens) - 1].gather(-1, named.clamp_min(0))
                response.target_prompt_logprobs = TensorData(torch.where(named >= 0, values, torch.zeros_like(values)))
            return response

        return APIFuture(run)


class TrainingClient:
    """Training calls on a model in this process. Gradients add up until `optim_step`, as on the service."""

    LOSSES = ("cross_entropy", "importance_sampling", "ppo")

    def __init__(
        self, model, tokenizer=None, pad_token_id: int = 0, eos_token_id=None, tempered_sample_logprobs: bool = True
    ):
        self.model, self.tokenizer = model, tokenizer
        self.pad_token_id, self.eos_token_id = pad_token_id, eos_token_id
        self.tempered_sample_logprobs = tempered_sample_logprobs
        self.optimizer = None
        self.calls: list[str] = []

    def get_tokenizer(self):
        return self.tokenizer

    def save_weights_and_get_sampling_client(
        self, name=None, retry_config=None, record_stability_info=False, kind="snapshot"
    ):
        """A sampling client on a copy of the weights as they are now ("snapshot"), or on the weights themselves
        ("inflight")."""
        self.calls.append("save_weights_and_get_sampling_client")
        model = self.model if kind == "inflight" else copy.deepcopy(self.model).requires_grad_(False)
        return SamplingClient(
            model, self.tokenizer, self.pad_token_id, self.eos_token_id, self.tempered_sample_logprobs
        )

    def _target_logprobs(self, datum: Datum) -> torch.Tensor:
        """The model's log-probabilities `[N]` or `[N, K]` of the datum's target tokens, with gradients."""
        tokens, targets = datum.model_input.to_ints(), _as_tensor(datum.loss_fn_inputs["target_tokens"]).long()
        if targets.shape[0] != len(tokens):
            raise ValueError(f"target_tokens has {targets.shape[0]} rows for an input of {len(tokens)} tokens")
        logp = _position_logprobs(self.model, tokens, grad=True)
        return logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1) if targets.dim() == 1 else logp.gather(-1, targets)

    def forward_backward(self, data, loss_fn: str, loss_fn_config=None) -> APIFuture:
        self.calls.append(f"forward_backward:{loss_fn}")

        def run():
            if loss_fn not in self.LOSSES:
                raise ValueError(f"unknown loss_fn {loss_fn!r}")
            config, total, outputs = dict(loss_fn_config or {}), 0.0, []
            for datum in data:
                inputs = datum.loss_fn_inputs
                allowed = (
                    {"target_tokens", "weights"}
                    if loss_fn == "cross_entropy"
                    else {"target_tokens", "logprobs", "advantages"}
                )
                if set(inputs) - allowed:
                    raise ValueError(f"{loss_fn} does not take {sorted(set(inputs) - allowed)}")
                target_logprobs = self._target_logprobs(datum)
                if loss_fn == "cross_entropy":
                    loss = (-target_logprobs * _as_tensor(inputs["weights"]).float()).sum()
                else:
                    ratio = torch.exp(target_logprobs - _as_tensor(inputs["logprobs"]).float())
                    advantages = _as_tensor(inputs["advantages"]).float()
                    if loss_fn == "ppo":
                        clipped = ratio.clamp(
                            config.get("clip_low_threshold", 0.8), config.get("clip_high_threshold", 1.2)
                        )
                        loss = -torch.minimum(ratio * advantages, clipped * advantages).sum()
                    else:
                        loss = -(ratio * advantages).sum()
                loss.backward()
                total += float(loss)
                outputs.append({"logprobs": TensorData(target_logprobs)})
            return ForwardBackwardOutput("ArrayRecord", outputs, {"loss:sum": total})

        return APIFuture(run)

    def forward_backward_custom(self, data, loss_fn, loss_type_input=None) -> APIFuture:
        """The client's own loss on the model's log-probabilities of the target tokens. The service does it in two
        passes; the gradient is the same."""
        self.calls.append("forward_backward_custom")

        def run():
            logprobs = [self._target_logprobs(datum) for datum in data]
            loss, metrics = loss_fn(list(data), logprobs)
            loss.backward()
            return ForwardBackwardOutput(
                "TorchLossReturn", [{"logprobs": TensorData(lp)} for lp in logprobs], dict(metrics)
            )

        return APIFuture(run)

    def optim_step(self, optim_params: AdamParams | None = None, adam_params: AdamParams | None = None) -> APIFuture:
        self.calls.append("optim_step")

        def run():
            params = optim_params or adam_params or AdamParams()
            if self.optimizer is None:
                self.optimizer = torch.optim.AdamW(
                    [p for p in self.model.parameters() if p.requires_grad],
                    lr=params.learning_rate,
                    betas=(params.beta1, params.beta2),
                    eps=params.eps,
                    weight_decay=params.weight_decay,
                )
            for group in self.optimizer.param_groups:
                group["lr"] = params.learning_rate
            if params.grad_clip_norm:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), params.grad_clip_norm)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            return {}

        return APIFuture(run)
