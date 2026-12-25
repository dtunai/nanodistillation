"""Working with Hugging Face TRL.

Two bridges. `rollout_func` lets TRL trainers that accept a rollout function (GRPO and those built on it) draw their
samples from any sampler of this library, which is how they can use an SGLang server. `trl_equivalent` names the TRL
trainer and settings that implement the same method as a recipe here, for anyone who wants TRL's own trainer.
"""

from __future__ import annotations

import warnings

from ..methods import Method
from ..step import encode_prompt, end_token_ids


def rollout_func(
    sampler,
    *,
    max_new_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
):
    """A rollout function in TRL's contract: called as `f(prompts, trainer)`, it returns a dict with `prompt_ids`,
    `completion_ids`, `logprobs` and `logprob_token_ids`, one completion for each prompt it is given. (TRL 1.20's
    GRPO trainer has already repeated each prompt `num_generations` times when it calls the function.)

    Settings left as None are read from the trainer (`max_completion_length`, `temperature`, `top_p`, `top_k`), as
    are its `chat_template_kwargs` and the end tokens of its model's generation config.
    The sampler must hold the weights the trainer is training for the samples to be on-policy; keeping a server in
    step with the trainer is the caller's job.

    TRL compares the returned log-probabilities with ones it computes at the trainer's temperature. At a temperature
    other than 1 the sampler must therefore report them after the temperature: SGLang does by default, vLLM with
    `--logprobs-mode processed_logprobs`, `LocalModel` with `sample_logprobs="processed"`. A sampler that reports the
    model's own gets one warning.
    """
    warned = []

    def run(prompts, trainer):
        tokenizer = getattr(trainer, "processing_class", None) or getattr(trainer, "tokenizer", None)
        args = trainer.args
        prompt_ids = [
            encode_prompt(tokenizer, prompt, **(getattr(trainer, "chat_template_kwargs", None) or {}))
            for prompt in prompts
        ]
        stops = end_token_ids(tokenizer, getattr(trainer, "model", None))
        pick = lambda value, name, default: (
            value
            if value is not None
            else (getattr(args, name, None) if getattr(args, name, None) is not None else default)
        )
        sampling_temperature = pick(temperature, "temperature", 1.0)
        rollouts = sampler.sample(
            prompt_ids,
            max_new_tokens=pick(max_new_tokens, "max_completion_length", 128),
            temperature=sampling_temperature,
            top_p=pick(top_p, "top_p", 1.0),
            top_k=pick(top_k, "top_k", 0) or 0,
            stop_token_ids=stops or None,
        )
        if rollouts.logprobs is None:
            raise ValueError(
                "this sampler reported no log-probabilities for its samples, which TRL's contract requires"
            )
        if rollouts.logprobs_are_raw and sampling_temperature != 1.0 and not warned:
            warned.append(True)
            warnings.warn(
                f"the sampler reports the model's own log-probabilities, but the samples are drawn at temperature {sampling_temperature}: TRL compares them with log-probabilities at that temperature. Use a sampler that reports them after the temperature.",
                RuntimeWarning,
                stacklevel=2,
            )
        return {
            "prompt_ids": rollouts.prompt_ids,
            "completion_ids": rollouts.completion_ids,
            "logprobs": [[[lp] for lp in seq] for seq in rollouts.logprobs],
            "logprob_token_ids": [[[token] for token in seq] for seq in rollouts.completion_ids],
        }

    return run


def trl_equivalent(method: Method) -> dict | None:
    """The TRL trainer and config values that implement this recipe, or None when TRL has none.

    Names are those of TRL 1.20. The returned dict has `trainer`, `config` (both import paths), `settings` (keyword
    arguments for the config) and `note`.
    """
    o = method.objective
    if method.name == "gkd":
        return dict(
            trainer="trl.DistillationTrainer",
            config="trl.DistillationConfig",
            settings={"beta": o.alpha},
            note="Pass the teacher as teacher_model.",
        )
    if method.name == "mopd":
        return dict(
            trainer="trl.DistillationTrainer",
            config="trl.DistillationConfig",
            settings={"beta": 1.0},
            note="Pass teacher_model as a dict of teachers and give the dataset a teacher_id column.",
        )
    if method.name == "opd_topk":
        return dict(
            trainer="trl.experimental.async_distillation.AsyncDistillationTrainer",
            config="trl.experimental.async_distillation.AsyncDistillationConfig",
            settings={"beta": o.alpha, "teacher_top_k": o.top_k, "add_tail_bucket": o.add_tail},
            note="The teacher is a vLLM server named in teacher_server_urls.",
        )
    if method.name == "iw_opd":
        return dict(
            trainer="trl.experimental.iw_opd.IWOPDTrainer",
            config="trl.experimental.iw_opd.IWOPDConfig",
            settings={"distillation_objective": "iw_opd", "iw_opd_gamma": o.gamma, "iw_opd_epsilon": o.epsilon},
            note="",
        )
    if method.name == "sdft":
        return dict(
            trainer="trl.experimental.sdft.SDFTTrainer",
            config="trl.experimental.sdft.SDFTConfig",
            settings={
                "distillation_alpha": o.alpha,
                "distillation_mode": "topk_logits",
                "distillation_topk": o.top_k,
                "distillation_add_tail": o.add_tail,
                "distillation_is_clip": o.is_clip,
                "num_loss_tokens_to_skip": o.skip_first,
                "teacher_model_kind": method.self_teacher,
                "teacher_update_rate": method.teacher_update_rate,
                "teacher_sync_steps": method.teacher_sync_steps,
                "teacher_prompt_template": method.view.template,
            },
            note="The dataset needs prompt and privileged_context columns.",
        )
    if method.name == "sdpo":
        return dict(
            trainer="trl.experimental.sdpo.SDPOTrainer",
            config="trl.experimental.sdpo.SDPOConfig",
            settings={
                "distillation_weight": 1.0,
                "distillation_alpha": 1.0,
                "distillation_mode": "sampled_token",
                "distillation_is_clip": o.is_clip,
                "teacher_model_kind": method.self_teacher,
                "teacher_update_rate": method.teacher_update_rate,
                "success_reward_threshold": method.success_threshold,
                "include_environment_feedback": method.view.feedback_column is not None,
            },
            note="Pass reward_funcs to the trainer.",
        )
    if method.name == "sdft_paper":
        return dict(
            trainer="trl.experimental.sdft.SDFTTrainer",
            config="trl.experimental.sdft.SDFTConfig",
            settings={
                "distillation_alpha": 0.0,
                "distillation_mode": "full_logits",
                "num_loss_tokens_to_skip": o.skip_first,
                "teacher_model_kind": "ema",
                "teacher_update_rate": method.teacher_update_rate,
                "teacher_prompt_template": method.view.template,
            },
            note="The dataset needs prompt and privileged_context columns.",
        )
    if method.name == "sdpo_paper":
        return dict(
            trainer="trl.experimental.sdpo.SDPOTrainer",
            config="trl.experimental.sdpo.SDPOConfig",
            settings={
                "distillation_weight": 1.0,
                "distillation_alpha": o.alpha,
                "distillation_mode": "topk_logits",
                "distillation_topk": o.top_k,
                "distillation_add_tail": o.add_tail,
                "teacher_model_kind": "ema",
                "success_reward_threshold": method.success_threshold,
                "include_environment_feedback": method.view.feedback_column is not None,
            },
            note="Pass reward_funcs to the trainer.",
        )
    if method.name == "opd":
        return dict(
            trainer="trl.experimental.server_distillation.ServerDistillationTrainer",
            config="trl.experimental.server_distillation.ServerDistillationConfig",
            settings={"beta": 1.0, "loss_top_k": 1, "reverse_kl_top_1_mode": "sampled"},
            note="The nearest TRL trainer: reverse KL on the realized token, with the teacher on a vLLM server named in teacher_model_server_url. With a teacher in this process, trl.DistillationTrainer at beta=1.0 computes the reverse KL over the whole vocabulary instead.",
        )
    return None
