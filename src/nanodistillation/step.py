"""One on-policy distillation step: sample from the student, show the samples to the teacher, compare.

The step is a plain function, so it runs inside `NanoDistillationTrainer`, inside a hand-written loop, or in a test.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from . import kernels
from .backends.local import LocalModel, completion_logits
from .backends.protocols import Rollouts
from .distributed import is_distributed_wrapped, model_input_device, unwrap_model
from .methods import Method
from .signals import TeacherSignal
from .teachers import Router
from .teachers.views import is_conversational


def encode_prompt(tokenizer, prompt, max_length: int | None = None, **template_args) -> list[int]:
    """Token ids for a text prompt or a list of chat messages, ready for the model to continue. `template_args` go
    to the chat template: a thinking switch such as `reasoning_effort` or `enable_thinking`, for example."""
    if is_conversational(prompt):
        ids = tokenizer.apply_chat_template(
            prompt, add_generation_prompt=True, tokenize=True, return_dict=False, **template_args
        )
    else:
        ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    ids = list(ids)
    if not ids:
        start = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
        if start is None:
            raise ValueError("an empty prompt needs a tokenizer with a bos or eos token")
        ids = [start]
    if max_length and len(ids) > max_length:
        ids = ids[-max_length:]  # keep the end of the prompt, as TRL does
    return ids


def end_token_ids(tokenizer, model=None) -> list[int]:
    """Every token that ends a completion: the tokenizer's end token and those of the model's generation config.
    A chat model often has more than one, an end-of-turn token next to the end-of-text token."""
    listed = getattr(getattr(unwrap_model(model), "generation_config", None), "eos_token_id", None)
    found = [tokenizer.eos_token_id, *(listed if isinstance(listed, (list, tuple)) else [listed])]
    return list(dict.fromkeys(int(token) for token in found if token is not None))


def pick_solutions(
    texts: list[str], rewards: list[float], group_size: int, threshold: float, reprompt_on_own_success: bool
) -> list[str | None]:
    """For each sample, a successful attempt at the same prompt to show the teacher, or None.

    Samples come in groups of `group_size` per prompt. Each sample is shown the first success of its group. Unless
    `reprompt_on_own_success`, a sample is never shown its own attempt: a success is shown another success of its
    group, and gets no solution when it is the only one. This is the rule of TRL's SDPO trainer
    (`dont_reprompt_on_self_success`, on by default there) and of the paper, which leaves the attempt itself out.
    """
    solutions: list[str | None] = [None] * len(texts)
    for start in range(0, len(texts), group_size):
        group = range(start, min(start + group_size, len(texts)))
        wins = [i for i in group if rewards[i] >= threshold]
        for i in group:
            shown = wins if reprompt_on_own_success else [j for j in wins if j != i]
            if shown:
                solutions[i] = texts[shown[0]]
    return solutions


@dataclass
class Prepared:
    """What a step has before the student is compared with the teacher: the samples, and the rows that will be
    distilled (`keep` indexes them among `rows`) with the prompt the teacher is shown for each."""

    rows: list[dict]
    prompt_ids: list[list[int]]
    rollouts: Rollouts
    rewards: list[float] | None
    keep: list[int]
    teacher_prompt_ids: list[list[int]]
    metrics: dict

    @property
    def kept_rows(self) -> list[dict]:
        return [self.rows[i] for i in self.keep]

    @property
    def kept_prompts(self) -> list[list[int]]:
        return [self.prompt_ids[i] for i in self.keep]

    @property
    def kept_completions(self) -> list[list[int]]:
        return [self.rollouts.completion_ids[i] for i in self.keep]


def prepare(
    tokenizer,
    rows: list[dict],
    method: Method,
    sampler,
    *,
    reward_fn=None,
    max_completion_length: int = 64,
    max_prompt_length: int | None = 512,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    num_generations: int = 1,
    rollouts: Rollouts | None = None,
    stop_token_ids: list[int] | None = None,
    chat_template_kwargs: dict | None = None,
    teacher_chat_template_kwargs: dict | None = None,
) -> Prepared:
    """The first half of a step, which does not depend on where the student is trained: encode the prompts, sample
    (or take `rollouts`), score the samples with `reward_fn` when the method needs a reward, and write the teacher's
    prompt for every row. `sampler` may be None when `rollouts` are given."""
    student_args = dict(chat_template_kwargs or {})
    teacher_args = student_args if teacher_chat_template_kwargs is None else dict(teacher_chat_template_kwargs)
    rows = [row for row in rows for _ in range(num_generations)]
    prompt_ids = [encode_prompt(tokenizer, row["prompt"], max_prompt_length, **student_args) for row in rows]

    if rollouts is None:
        rollouts = sampler.sample(
            prompt_ids,
            max_new_tokens=max_completion_length,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop_token_ids=stop_token_ids or None,
        )
    completions = rollouts.completion_ids
    if len(completions) != len(rows):
        raise ValueError(
            f"{len(completions)} completions for {len(rows)} prompts: the samples must be for exactly these rows"
        )

    solutions: list[str | None] = [None] * len(rows)
    rewards = None
    if method.needs_reward:
        if reward_fn is None:
            raise ValueError(f"method {method.name!r} needs a reward_fn")
        texts = tokenizer.batch_decode(completions, skip_special_tokens=True)
        rewards = [float(r) for r in reward_fn(rows, texts)]
        solutions = pick_solutions(
            texts, rewards, num_generations, method.success_threshold, method.reprompt_on_own_success
        )

    teacher_prompts = [method.view.teacher_prompt(row, solution=solutions[i]) for i, row in enumerate(rows)]
    keep = [i for i, prompt in enumerate(teacher_prompts) if prompt is not None and len(completions[i]) > 0]
    metrics = {
        "completion_length": sum(len(c) for c in completions) / max(len(completions), 1),
        "distilled_fraction": len(keep) / max(len(rows), 1),
    }
    if rewards is not None:
        metrics["reward"] = sum(rewards) / len(rewards)
    teacher_prompt_ids = [encode_prompt(tokenizer, teacher_prompts[i], None, **teacher_args) for i in keep]
    return Prepared(rows, prompt_ids, rollouts, rewards, keep, teacher_prompt_ids, metrics)


def ask_teacher(
    method: Method,
    teacher,
    prepared: Prepared,
    student_top_ids: Callable[[int], list[list[list[int]]]] | None = None,
) -> TeacherSignal:
    """Ask the teacher for what the method's objective needs, and for nothing more.

    student_top_ids: `k -> candidate ids`, the student's k most probable tokens at every completion position of
        every kept row. Called only when the objective works on the student's own tokens and the teacher cannot give
        full logits.
    """
    if method.teacher == "routed" and isinstance(teacher, dict):
        teacher = Router(teacher)
    if teacher is None:
        raise ValueError(f"method {method.name!r} needs a teacher")
    capabilities = set(getattr(teacher, "capabilities", ()))
    needs = method.objective.needs()
    tau = method.objective.temperature
    # A teacher's log-probabilities have to be asked for at the objective's temperature. Its full logits come back as
    # the model gave them, and the objective applies the temperature when it reads them.
    request: dict = {} if tau == 1.0 else {"temperature": tau}
    if needs.get("dense"):
        if "dense" not in capabilities:
            raise NotImplementedError(
                f"objective mode {method.objective.mode!r} needs full teacher logits, which this teacher does not return; use teacher_topk or sampled_token"
            )
        request["dense"] = True
    elif needs.get("candidates") == "student_topk":
        if "dense" in capabilities:
            request["dense"] = True
        elif "candidates" in capabilities:
            if student_top_ids is None:
                raise NotImplementedError(
                    "the student's top tokens are not known here, so the teacher cannot be asked about them"
                )
            request["candidate_ids"] = student_top_ids(method.objective.top_k)
        else:
            raise NotImplementedError(
                "this teacher returns only its own top tokens, so it cannot be projected onto the student's; use teacher_topk or sampled_token, or an SGLang or local teacher"
            )
    elif needs.get("top_k"):
        request["top_k"] = needs["top_k"]

    completions = prepared.kept_completions
    if isinstance(teacher, Router):
        signal = teacher.score_rows(prepared.kept_rows, prepared.teacher_prompt_ids, completions, **request)
    else:
        signal = teacher.score(prepared.teacher_prompt_ids, completions, **request)
    expected = (len(completions), max(len(c) for c in completions))
    if tuple(signal.actual_logprobs.shape) != expected:
        raise ValueError(
            f"the teacher scored {tuple(signal.actual_logprobs.shape)} (sequences, positions) where the completions are {expected}; a served teacher that cuts a sequence short (its context is too small) answers like this"
        )
    return signal


def comparable_rollout_logprobs(
    rollouts: Rollouts, objective_temperature: float, temperature: float, top_p: float, top_k: int
) -> bool:
    """Whether the log-probabilities recorded with the samples can stand next to the student's and the teacher's.

    Those are the models' own, at the objective's temperature. So the objective must be at temperature 1, and the
    recorded ones must be the sampling model's own too: reported as such by the sampler, or the same number anyway
    because the samples were drawn at temperature 1 without top-k or top-p.
    """
    if rollouts.logprobs is None or objective_temperature != 1.0:
        return False
    return rollouts.logprobs_are_raw or (temperature == 1.0 and top_p >= 1.0 and not top_k)


def distill_step(
    student,
    tokenizer,
    rows: list[dict],
    method: Method,
    *,
    teacher=None,
    sampler=None,
    reward_fn=None,
    max_completion_length: int = 64,
    max_prompt_length: int | None = 512,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    num_generations: int = 1,
    rollouts: Rollouts | None = None,
    stop_token_ids: list[int] | None = None,
    chat_template_kwargs: dict | None = None,
    teacher_chat_template_kwargs: dict | None = None,
) -> tuple[torch.Tensor, dict]:
    """Returns `(loss, metrics)`. The loss carries gradients for the student only.

    teacher: a scorer for "external" methods, a dict of scorers or a `Router` for "routed" methods, a `SelfTeacher`
        for "self" methods.
    sampler: where the student's samples come from. Default: the student itself, in this process. A served sampler
        must hold the student's current weights for the samples to be on-policy.
    reward_fn: `(rows, completion_texts) -> list[float]`, for methods that need a reward.
    rollouts: samples drawn elsewhere for exactly these rows, in place of sampling here.
    stop_token_ids: the tokens that end a completion. Default: `end_token_ids(tokenizer, student)`.
    chat_template_kwargs: arguments for the tokenizer's chat template when the prompt is a list of messages, such as
        a thinking switch. `teacher_chat_template_kwargs` are those for the teacher's prompt; left out, the teacher
        gets the student's. The completion is scored after both prompts, so the two must end where the same
        continuation makes sense: a prompt that already opens a thinking block does not go with one that does not.
    """
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    stops = end_token_ids(tokenizer, student) if stop_token_ids is None else list(stop_token_ids)
    if rollouts is None and sampler is None:
        sampler = LocalModel(student, pad_id, stops)
    prepared = prepare(
        tokenizer,
        rows,
        method,
        sampler,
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
    rollouts, keep, metrics = prepared.rollouts, prepared.keep, prepared.metrics
    if not keep:
        if is_distributed_wrapped(student) and pad_id is not None:
            # Keep distributed reducers (DDP/FSDP/DeepSpeed) in lockstep when one rank keeps no rows.
            input_device = model_input_device(student)
            dummy = torch.tensor([[pad_id]], dtype=torch.long, device=input_device)
            extra = {"use_cache": False} if hasattr(getattr(unwrap_model(student), "config", None), "use_cache") else {}
            zero = student(input_ids=dummy, attention_mask=torch.ones_like(dummy), **extra).logits.sum() * 0.0
        else:
            trainable = [p for p in student.parameters() if p.requires_grad]
            zero = (
                sum(p.sum() for p in trainable) * 0.0
                if trainable
                else torch.tensor(0.0, device=model_input_device(student))
            )
        return zero, {**metrics, "loss": 0.0}
    kept_completions = prepared.kept_completions

    student_logits, targets, mask = completion_logits(student, prepared.kept_prompts, kept_completions, pad_id)

    def student_top_ids(k: int) -> list[list[list[int]]]:
        top = torch.topk(student_logits.detach(), min(k, student_logits.shape[-1]), dim=-1).indices.cpu()
        return [[top[b, t].tolist() for t in range(len(kept_completions[b]))] for b in range(len(keep))]

    signal = ask_teacher(method, teacher, prepared, student_top_ids).to(student_logits.device)
    signal.mask = mask

    rollout_logprobs = None
    if comparable_rollout_logprobs(rollouts, method.objective.temperature, temperature, top_p, top_k):
        rollout_logprobs = torch.zeros(mask.shape, device=student_logits.device)
        for b, i in enumerate(keep):
            values = rollouts.logprobs[i]
            if len(values) != len(kept_completions[b]):
                raise ValueError(
                    f"rollout {i} has {len(values)} log-probabilities for {len(kept_completions[b])} completion tokens"
                )
            rollout_logprobs[b, : len(values)] = torch.tensor(values, device=student_logits.device)
        rollout_logprobs = torch.nan_to_num(rollout_logprobs, nan=0.0)

    loss = method.objective(student_logits, targets, signal, rollout_logprobs)

    with torch.no_grad():
        student_logp = kernels.selected_logprob(student_logits, targets.unsqueeze(-1)).squeeze(-1)
        known = mask & torch.isfinite(signal.actual_logprobs)
        count = known.sum().clamp_min(1)
        metrics.update(
            loss=float(loss.detach()),
            student_logprob=float((student_logp * known).sum() / count),
            teacher_logprob=float(
                (torch.where(known, signal.actual_logprobs, torch.zeros_like(student_logp))).sum() / count
            ),
            teacher_missing=float((mask & ~known).sum() / mask.sum().clamp_min(1)),
        )
    return loss, metrics
