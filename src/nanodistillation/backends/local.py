"""A model in this process, as a sampler and as a scorer. It is the only backend that can return full logits."""

from __future__ import annotations

import contextlib

import torch

from .. import kernels
from ..distributed import inference_context, model_input_device, needs_synced_gpus, unwrap_model
from ..signals import TeacherSignal
from .protocols import Rollouts


def pad_sequences(
    sequences: list[list[int]], pad_id: int, side: str = "right", device=None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns `(ids, attention_mask)` for token id lists of unequal length."""
    width = max((len(s) for s in sequences), default=0)
    ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(sequences), width), dtype=torch.long)
    for i, seq in enumerate(sequences):
        if not seq:
            continue
        if side == "right":
            ids[i, : len(seq)] = torch.tensor(seq)
            mask[i, : len(seq)] = 1
        else:
            ids[i, width - len(seq) :] = torch.tensor(seq)
            mask[i, width - len(seq) :] = 1
    return (ids.to(device), mask.to(device)) if device is not None else (ids, mask)


def completion_logits(
    model, prompt_ids: list[list[int]], completion_ids: list[list[int]], pad_id: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One forward pass over prompt plus completion, returning what predicts each completion token.

    Returns `(logits [B, T, V], completion ids [B, T], mask [B, T])`, right-padded to the longest completion. The
    caller decides whether gradients flow: wrap the call in `torch.no_grad()` for a teacher.
    """
    for p in prompt_ids:
        if not p:
            raise ValueError("a prompt needs at least one token, so that the first completion token has a context")
    input_device = model_input_device(model)
    ids, attention = pad_sequences(
        [p + c for p, c in zip(prompt_ids, completion_ids, strict=True)], pad_id, "right", input_device
    )
    extra = {"use_cache": False} if hasattr(getattr(unwrap_model(model), "config", None), "use_cache") else {}
    logits = model(input_ids=ids, attention_mask=attention, **extra).logits
    out_device = logits.device
    B, T = len(prompt_ids), max((len(c) for c in completion_ids), default=0)
    index = torch.zeros((B, T), dtype=torch.long, device=out_device)
    mask = torch.zeros((B, T), dtype=torch.bool, device=out_device)
    targets = torch.zeros((B, T), dtype=torch.long, device=out_device)
    for b, (p, c) in enumerate(zip(prompt_ids, completion_ids, strict=True)):
        n = len(c)
        if n:
            index[b, :n] = torch.arange(len(p) - 1, len(p) - 1 + n, device=out_device)
            mask[b, :n] = True
            targets[b, :n] = torch.tensor(c, device=out_device)
    picked = logits.gather(1, index.unsqueeze(-1).expand(-1, -1, logits.shape[-1]))
    return picked, targets, mask


@contextlib.contextmanager
def eval_mode(model):
    """Run a block with dropout off, then put the model back in the mode it was in."""
    was_training = model.training
    model.eval()
    try:
        yield model
    finally:
        model.train(was_training)


class LocalModel:
    """Wraps a causal language model that lives in this process."""

    capabilities = frozenset({"sample", "score", "top_k", "candidates", "dense", "rollout_logprobs"})

    def __init__(
        self, model, pad_token_id: int, eos_token_id: int | list[int] | None = None, sample_logprobs: str = "raw"
    ):
        if sample_logprobs not in {"raw", "processed"}:
            raise ValueError(f"sample_logprobs is 'raw' or 'processed', got {sample_logprobs!r}")
        self.model = model
        self.pad_token_id = pad_token_id
        self.eos_token_ids = (
            [] if eos_token_id is None else ([eos_token_id] if isinstance(eos_token_id, int) else list(eos_token_id))
        )
        self.sample_logprobs = sample_logprobs

    @torch.no_grad()
    def sample(
        self, prompt_ids, *, max_new_tokens=128, temperature=1.0, top_p=1.0, top_k=0, stop_token_ids=None
    ) -> Rollouts:
        """Ancestral sampling with `model.generate`.

        The log-probabilities returned are, by default ("raw"), the model's own for each sampled token, before
        temperature, top-k and top-p: what a distillation loss compares with a teacher's log-probability, and what a
        vLLM server reports by default. With `sample_logprobs="processed"` they are those of the distribution the
        tokens were drawn from, which is what an importance ratio against a tempered policy needs (TRL's GRPO).
        At temperature 1 without top-k or top-p the two are the same.
        """
        model, raw = self.model, self.sample_logprobs == "raw"
        stops = list(stop_token_ids if stop_token_ids is not None else self.eos_token_ids)
        with eval_mode(model), inference_context(model) as unwrapped:
            device = model_input_device(unwrapped)
            ids, attention = pad_sequences(prompt_ids, self.pad_token_id, "left", device)
            extra: dict = {}
            if getattr(getattr(unwrapped, "config", None), "use_cache", None) is False:
                extra["use_cache"] = (
                    True  # keep KV cache on during generation when gradient checkpointing turned it off
                )
            if needs_synced_gpus(model):
                extra["synced_gpus"] = True
            out = unwrapped.generate(
                input_ids=ids,
                attention_mask=attention,
                do_sample=True,
                temperature=max(float(temperature), 1e-6),
                top_p=float(top_p),
                top_k=int(top_k) if top_k else None,
                max_new_tokens=int(max_new_tokens),
                pad_token_id=self.pad_token_id,
                eos_token_id=stops or None,
                return_dict_in_generate=True,
                # one tensor of the size of the vocabulary is kept for every step: ask only for the kind that is used
                output_scores=not raw,
                output_logits=raw,
                **extra,
            )
        per_step = out.logits if raw else out.scores
        generated = out.sequences[:, ids.shape[1] :]
        steps = generated.shape[1]
        chosen = (
            torch.stack(
                [
                    kernels.selected_logprob(per_step[t], generated[:, t : t + 1].to(per_step[t].device)).squeeze(-1)
                    for t in range(steps)
                ],
                dim=1,
            )
            if steps
            else torch.zeros(generated.shape)
        )
        completions, logprobs = [], []
        for b in range(generated.shape[0]):
            tokens = generated[b].tolist()
            end = next((t + 1 for t, token in enumerate(tokens) if token in stops), steps)
            completions.append(tokens[:end])
            logprobs.append(chosen[b, :end].tolist())
        return Rollouts(
            prompt_ids=[list(p) for p in prompt_ids],
            completion_ids=completions,
            logprobs=logprobs,
            logprobs_are_raw=raw,
        )

    @torch.no_grad()
    def score(
        self, prompt_ids, completion_ids, *, top_k=0, candidate_ids=None, dense=False, temperature=1.0
    ) -> TeacherSignal:
        with eval_mode(self.model), inference_context(self.model) as unwrapped:
            logits, targets, mask = completion_logits(unwrapped, prompt_ids, completion_ids, self.pad_token_id)
        # The log-probabilities are taken at `temperature`. Full logits are returned as the model gave them: an
        # objective that reads them applies its temperature itself, and must not find it applied already.
        signal = TeacherSignal.from_logits(
            logits, targets, mask, keep_logits=dense, top_k=top_k or None, temperature=temperature
        )
        if candidate_ids is not None and not dense:
            width = max((len(pos) for seq in candidate_ids for pos in seq), default=1)
            ids = torch.full((len(prompt_ids), mask.shape[1], width), -1, dtype=torch.long, device=logits.device)
            for b, seq in enumerate(candidate_ids):
                for t, pos in enumerate(seq):
                    ids[b, t, : len(pos)] = torch.tensor(pos, device=logits.device)
            lps = kernels.selected_logprob(logits, ids.clamp_min(0), temperature)
            lps = torch.where(ids >= 0, lps, torch.full_like(lps, float("-inf")))
            signal = TeacherSignal(signal.actual_logprobs, signal.mask, ids, lps, None)
        return signal
