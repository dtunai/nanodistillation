"""Training a student that lives on Tinker, the training API of Thinking Machines Lab.

On Tinker the student's weights and its forward pass stay on the service. The client samples, builds the data and
says which loss to take. `TinkerStudent` does one on-policy distillation step that way: it samples from the student,
has a teacher score the samples (a `TinkerModel`, or any other scorer of this library: vLLM, SGLang, a model in this
process), and sends the result to the training client.

Which training call carries a recipe, as the Tinker documentation describes them (tinker 0.43.0, read 25 December
2026):

- The sampled-token recipes (opd, iw_opd, mopd) go as the built-in `importance_sampling` loss, with the teacher's
  log-ratio as the advantage. This is what Tinker's own cookbook does for on-policy distillation, and it costs one
  pass. It is used when the samples' recorded log-probabilities can stand for the student's.
- Everything else goes through `forward_backward_custom`: the service returns the student's log-probabilities of the
  tokens named in `target_tokens`, here the realized token and the tokens of the objective's support, and the loss of
  this library is computed on them. Tinker's documentation gives it about 1.5 times the compute of a built-in loss.
- An objective over the whole vocabulary (gkd, opsd, sdft_paper) cannot be trained on Tinker, which returns no full
  logits; neither can a temperature other than 1, nor a moving-average self-teacher, which needs the weights.

The loss and its gradient are those of `distill_step`: the tests train one model both ways and compare.
"""

from __future__ import annotations

import torch

from ..backends.tinker import TinkerModel, import_tinker, sdk_type, wait
from ..methods import Method
from ..objectives import iw_opd_weights, realized_token_advantage, reduce
from ..step import ask_teacher, comparable_rollout_logprobs, end_token_ids, prepare


def _padded(rows: list[list[float]], width: int) -> torch.Tensor:
    return torch.tensor([list(row) + [0.0] * (width - len(row)) for row in rows], dtype=torch.float32).reshape(
        len(rows), width
    )


class TinkerStudent:
    """A student trained and sampled on Tinker.

    training_client: a `tinker.TrainingClient`.
    sdk: the `tinker` module; imported when left out.
    sample_top_k: ask the sampler for the student's k most probable tokens at every position. An objective on the
        student's own top tokens (opd_student_topk, sdft, sdpo_paper) needs them, with k at least its `top_k`.
    raw_sample_logprobs: see `TinkerModel`.
    """

    def __init__(self, training_client, *, sdk=None, sample_top_k: int = 0, raw_sample_logprobs: bool = False):
        self.training = training_client
        self.sdk = sdk if sdk is not None else import_tinker()
        self.sample_top_k, self.raw_sample_logprobs = int(sample_top_k), raw_sample_logprobs
        self._sampler: TinkerModel | None = None

    @property
    def sampler(self) -> TinkerModel:
        """A sampler on the student's current weights. A new one is made after every optimizer step taken here."""
        if self._sampler is None:
            client = wait(self.training.save_weights_and_get_sampling_client())
            self._sampler = TinkerModel(
                client, sdk=self.sdk, sample_top_k=self.sample_top_k, raw_sample_logprobs=self.raw_sample_logprobs
            )
        return self._sampler

    def refresh(self) -> None:
        """Forget the sampler, so that the next samples come from the weights as they are then. Call it after an
        optimizer step taken outside `distill_step`."""
        self._sampler = None

    def distill_step(
        self,
        tokenizer,
        rows: list[dict],
        method: Method,
        *,
        teacher,
        sampler=None,
        reward_fn=None,
        loss: str = "auto",
        learning_rate: float | None = None,
        optim_params=None,
        max_completion_length: int = 64,
        max_prompt_length: int | None = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        num_generations: int = 1,
        rollouts=None,
        stop_token_ids: list[int] | None = None,
        chat_template_kwargs: dict | None = None,
        teacher_chat_template_kwargs: dict | None = None,
    ) -> dict:
        """One step: sample, score, send the loss to the training client. Returns the metrics.

        teacher: a scorer, a dict of scorers or a `Router`. A self-teaching method needs one named too: a
            `TinkerModel` on the base model for the student's starting weights, `self.sampler` for its current ones.
        loss: "builtin" sends Tinker's `importance_sampling` loss, "custom" this library's loss through
            `forward_backward_custom`, "auto" the first where it is the same thing and the second otherwise.
        learning_rate, optim_params: give one to take an optimizer step after the gradients (`optim_params` is a
            `tinker.types.AdamParams`). With neither, the gradients are left to add up, and the optimizer step and
            `refresh()` are the caller's.
        The other arguments are those of `nanodistillation.distill_step`.
        """
        objective = method.objective
        if objective.temperature != 1.0:
            raise NotImplementedError(
                "Tinker returns log-probabilities at temperature 1; an objective at another temperature needs the student's logits"
            )
        if objective.mode == "full_logits":
            raise NotImplementedError(
                f"method {method.name!r} compares the whole vocabulary, and Tinker returns no full logits; use a recipe on top tokens or on the sampled token"
            )
        if loss not in {"auto", "builtin", "custom"}:
            raise ValueError(f"loss is 'auto', 'builtin' or 'custom', got {loss!r}")
        stops = end_token_ids(tokenizer) if stop_token_ids is None else list(stop_token_ids)
        prepared = prepare(
            tokenizer,
            rows,
            method,
            None if rollouts is not None else (sampler or self.sampler),
            reward_fn=reward_fn,
            max_completion_length=max_completion_length,
            max_prompt_length=max_prompt_length,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            num_generations=num_generations,
            rollouts=rollouts,
            stop_token_ids=stops,
            chat_template_kwargs=chat_template_kwargs,
            teacher_chat_template_kwargs=teacher_chat_template_kwargs,
        )
        rollouts, keep, metrics = prepared.rollouts, prepared.keep, dict(prepared.metrics)
        if not keep:
            return {**metrics, "loss": 0.0}
        prompts, completions = prepared.kept_prompts, prepared.kept_completions
        lengths = [len(c) for c in completions]
        B, T = len(keep), max(lengths)

        def student_top_ids(k: int) -> list[list[list[int]]]:
            if rollouts.top_ids is None:
                raise NotImplementedError(
                    f"method {method.name!r} works on the student's own top tokens, which the samples do not carry; make the student with sample_top_k={k} or more"
                )
            return [[list(row[:k]) for row in rollouts.top_ids[i]] for i in keep]

        signal = ask_teacher(method, teacher, prepared, student_top_ids).to(torch.device("cpu"))
        mask = torch.tensor([[t < n for t in range(T)] for n in lengths], dtype=torch.bool).reshape(B, T)
        signal.mask = mask

        recorded = None
        if comparable_rollout_logprobs(rollouts, objective.temperature, temperature, top_p, top_k):
            recorded = torch.nan_to_num(_padded([rollouts.logprobs[i] for i in keep], T), nan=0.0)

        support_ids = None
        if objective.mode == "teacher_topk":
            support_ids = objective.support_ids(signal)
        elif objective.mode == "student_topk":
            tops = student_top_ids(objective.top_k)
            width = max(len(row) for seq in tops for row in seq)
            support_ids = torch.full((B, T, width), -1, dtype=torch.long)
            for b, seq in enumerate(tops):
                for t, row in enumerate(seq):
                    support_ids[b, t, : len(row)] = torch.tensor(row, dtype=torch.long)

        same_as_builtin = objective.mode == "sampled_token" and objective.is_clip is None and recorded is not None
        if loss == "builtin" and not same_as_builtin:
            raise ValueError(
                "Tinker's importance_sampling loss carries this recipe only when it is on the sampled token, has no importance clip, and the samples' recorded log-probabilities can stand for the student's; use loss='custom'"
            )
        datum, model_input, tensor_data = (sdk_type(self.sdk, name) for name in ("Datum", "ModelInput", "TensorData"))
        sequences = [list(p) + list(c) for p, c in zip(prompts, completions, strict=True)]
        counted = mask.clone()
        if objective.skip_first:
            counted[:, : objective.skip_first] = False

        captured: dict = {}
        if loss != "custom" and same_as_builtin:
            weights = None
            if objective.position_weighting == "iw_opd":
                gap = torch.where(mask, signal.actual_logprobs - recorded, torch.zeros_like(recorded))
                weights = iw_opd_weights(gap, mask, objective.gamma, objective.epsilon)
            advantage = realized_token_advantage(recorded, signal, weights, objective.advantage_clip)
            # Tinker sums over tokens where this library takes the mean over the batch's counted tokens
            advantage = torch.where(counted, advantage, torch.zeros_like(advantage)) / counted.sum().clamp_min(1)
            data = []
            for b, sequence in enumerate(sequences):
                n, rows_n = lengths[b], len(sequence) - 1
                sampled, reward = torch.zeros(rows_n), torch.zeros(rows_n)
                sampled[rows_n - n :], reward[rows_n - n :] = recorded[b, :n], advantage[b, :n]
                data.append(
                    datum(
                        model_input=model_input.from_ints(tokens=sequence[:-1]),
                        loss_fn_inputs={
                            "target_tokens": tensor_data.from_torch(torch.tensor(sequence[1:], dtype=torch.long)),
                            "logprobs": tensor_data.from_torch(sampled),
                            "advantages": tensor_data.from_torch(reward),
                        },
                    )
                )
            future = self.training.forward_backward(data, loss_fn="importance_sampling")
            captured.update(loss=float(-(recorded * advantage).sum()), path="importance_sampling")
            student_logp = recorded
        else:
            width = 0 if support_ids is None else support_ids.shape[-1]
            data = []
            for b, sequence in enumerate(sequences):
                n, rows_n = lengths[b], len(sequence) - 1
                targets = torch.zeros((rows_n, 1 + width), dtype=torch.long)
                targets[:, 0] = torch.tensor(sequence[1:], dtype=torch.long)  # the realized token, in the first column
                if width:
                    targets[rows_n - n :, 1:] = support_ids[b, :n].clamp_min(0)
                data.append(
                    datum(
                        model_input=model_input.from_ints(tokens=sequence[:-1]),
                        loss_fn_inputs={"target_tokens": tensor_data.from_torch(targets if width else targets[:, 0])},
                    )
                )

            def on_logprobs(_data, logprobs):
                """This library's loss on the student's log-probabilities of the named tokens, one tensor per datum:
                `[N]`, or `[N, 1 + K]` with the realized token first."""
                parts = []
                for b, values in enumerate(logprobs):
                    values = values if values.dim() == 2 else values.unsqueeze(-1)
                    part = values[values.shape[0] - lengths[b] :]
                    parts.append(torch.nn.functional.pad(part, (0, 0, 0, T - lengths[b])))
                stacked = torch.stack(parts).float()
                realized = stacked[..., 0]
                per_token = objective.per_token_on_logprobs(
                    realized, signal, support_ids, stacked[..., 1:] if width else None, recorded
                )
                value = reduce(per_token, mask, objective.skip_first)
                captured.update(loss=float(value.detach()), path="custom", realized=realized.detach())
                return value, {"nanodistillation/loss": float(value.detach())}

            future = self.training.forward_backward_custom(data, on_logprobs)
            student_logp = None

        step = None
        if optim_params is not None or learning_rate is not None:
            if optim_params is None:
                optim_params = sdk_type(self.sdk, "AdamParams")(learning_rate=float(learning_rate))
            step = self.training.optim_step(optim_params)  # queued behind the gradients, as the service orders them
        result = wait(future)
        if step is not None:
            wait(step)
            self.refresh()

        if student_logp is None:
            student_logp = captured.pop("realized")
        known = mask & torch.isfinite(signal.actual_logprobs)
        count = known.sum().clamp_min(1)
        metrics.update(
            loss=captured["loss"],
            training_call=captured["path"],
            student_logprob=float(torch.where(known, student_logp, torch.zeros_like(student_logp)).sum() / count),
            teacher_logprob=float(
                torch.where(known, signal.actual_logprobs, torch.zeros_like(signal.actual_logprobs)).sum() / count
            ),
            teacher_missing=float((mask & ~known).sum() / mask.sum().clamp_min(1)),
        )
        for key, value in (getattr(result, "metrics", None) or {}).items():
            metrics[f"tinker/{key}"] = value
        return metrics
