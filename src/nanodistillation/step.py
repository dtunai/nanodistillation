"""One on-policy distillation step: sample from the student, show the samples to the teacher, compare.

The step is a plain function, so it runs inside `NanoDistillationTrainer`, inside a hand-written loop, or in a test.
"""

from __future__ import annotations

import torch

from . import kernels
from .backends.local import LocalModel, completion_logits
from .backends.protocols import Rollouts
from .methods import Method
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
    listed = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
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
    student_args = dict(chat_template_kwargs or {})
    teacher_args = student_args if teacher_chat_template_kwargs is None else dict(teacher_chat_template_kwargs)
    rows = [row for row in rows for _ in range(num_generations)]
    prompt_ids = [encode_prompt(tokenizer, row["prompt"], max_prompt_length, **student_args) for row in rows]

    if rollouts is None:
        sampler = sampler or LocalModel(student, pad_id, stops)
        rollouts = sampler.sample(
            prompt_ids,
            max_new_tokens=max_completion_length,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop_token_ids=stops or None,
        )
    completions = rollouts.completion_ids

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
    if not keep:
        zero = sum(p.sum() for p in student.parameters() if p.requires_grad) * 0.0
        return zero, {**metrics, "loss": 0.0}

    kept_rows = [rows[i] for i in keep]
    kept_prompts = [prompt_ids[i] for i in keep]
    kept_completions = [completions[i] for i in keep]
    teacher_prompt_ids = [encode_prompt(tokenizer, teacher_prompts[i], None, **teacher_args) for i in keep]

    student_logits, targets, mask = completion_logits(student, kept_prompts, kept_completions, pad_id)

    if method.teacher == "routed" and isinstance(teacher, dict):
        teacher = Router(teacher)
    if teacher is None:
        raise ValueError(f"method {method.name!r} needs a teacher")
    capabilities = set(getattr(teacher, "capabilities", ()))
    needs = method.objective.needs()
    tau = method.objective.temperature
    # A teacher that returns full logits is brought to the objective's temperature by the objective itself; one that
    # returns log-probabilities has to be asked for them at that temperature.
    request: dict = {} if tau == 1.0 or needs.get("dense") else {"temperature": tau}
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
            k = min(method.objective.top_k, student_logits.shape[-1])
            top = torch.topk(student_logits.detach(), k, dim=-1).indices.cpu()
            request["candidate_ids"] = [
                [top[b, t].tolist() for t in range(len(kept_completions[b]))] for b in range(len(keep))
            ]
        else:
            raise NotImplementedError(
                "this teacher returns only its own top tokens, so it cannot be projected onto the student's; use teacher_topk or sampled_token, or an SGLang or local teacher"
            )
    elif needs.get("top_k"):
        request["top_k"] = needs["top_k"]

    if isinstance(teacher, Router):
        signal = teacher.score_rows(kept_rows, teacher_prompt_ids, kept_completions, **request)
    else:
        signal = teacher.score(teacher_prompt_ids, kept_completions, **request)
    signal = signal.to(student_logits.device)
    signal.mask = mask

    # The samples' recorded log-probabilities are the model's own, at temperature 1, so they are comparable with the
    # student's and the teacher's only when the objective is at temperature 1 too.
    rollout_logprobs = None
    if rollouts.logprobs is not None and tau == 1.0:
        rollout_logprobs = torch.zeros(mask.shape, device=student_logits.device)
        for b, i in enumerate(keep):
            values = rollouts.logprobs[i]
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
