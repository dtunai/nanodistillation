"""`NanoDistillationTrainer`: the step, run by a `transformers.Trainer`.

It keeps the conventions of Hugging Face TRL's distillation trainers: a dataset with a `prompt` column (text or chat
messages), an optional `privileged_context` column for self-teaching methods and a `teacher_id` column for routed
teachers; generation settings named `max_completion_length`, `temperature`, `top_p`, `top_k`, `num_generations`.
"""

from __future__ import annotations

import warnings
from collections import defaultdict

from transformers import Trainer, TrainerCallback, TrainingArguments

from .. import methods as method_registry
from ..backends import ServerError, check_tokenizer
from ..distributed import model_input_device
from ..methods import Method
from ..step import distill_step
from ..sync import WeightSync
from ..teachers import Router, SelfTeacher


def _teacher_on_other_device(teacher, student_device) -> bool:
    """Whether `teacher` (or any routed teacher) holds a local model on a different device than `student_device`."""
    scorers = teacher.teachers.values() if isinstance(teacher, Router) else (teacher,)
    for scorer in scorers:
        model = getattr(scorer, "model", None)
        if model is None:
            continue
        try:
            if model_input_device(model) != student_device:
                return True
        except StopIteration:
            continue
    return False


def _collate(rows):
    return {"rows": list(rows)}


def disable_dropout(model) -> int:
    """Set every dropout layer of the model to zero, as TRL's distillation trainers do by default: with dropout on,
    the student that is compared with the teacher is not the student that sampled. Returns the number of layers."""
    import torch

    count = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
            count += 1
    return count


class _TeacherSync(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer

    def on_step_end(self, args, state, control, **kwargs):
        teacher = self.trainer.teacher
        if isinstance(teacher, SelfTeacher):
            student = getattr(self.trainer, "model_wrapped", None) or self.trainer.model
            teacher.step(student, state.global_step)


class _SamplerSync(TrainerCallback):
    def __init__(self, trainer, owns_syncer: bool):
        self.trainer = trainer
        self.owns_syncer = owns_syncer

    def on_train_begin(self, args, state, control, **kwargs):
        syncer = self.trainer.sampler_sync
        if syncer is not None and syncer.sync_on_start:
            student = getattr(self.trainer, "model_wrapped", None) or self.trainer.model
            syncer.sync(student, accelerator=self.trainer.accelerator)

    def on_step_end(self, args, state, control, **kwargs):
        syncer = self.trainer.sampler_sync
        if syncer is not None:
            student = getattr(self.trainer, "model_wrapped", None) or self.trainer.model
            syncer.step(student, state.global_step, accelerator=self.trainer.accelerator)

    def on_train_end(self, args, state, control, **kwargs):
        if self.owns_syncer and self.trainer.sampler_sync is not None:
            self.trainer.sampler_sync.close()


class NanoDistillationTrainer(Trainer):
    """Trains `model` with an on-policy distillation method.

    method: a `Method`, or the name of a registered one ("opd", "gkd", "opd_topk", "iw_opd", "mopd", "sdft", "opsd",
        "sdpo").
    teacher: for an external method, a scorer (`LocalModel`, `VLLMServer`, `SGLangServer`); for a routed method, a
        dict of scorers by teacher id; for a self-teaching method, leave it out.
    sampler: where the student's samples come from. Default: the model being trained, in this process.
    reward_fn: `(rows, completion_texts) -> list[float]`, for methods that need one.
    stop_token_ids, chat_template_kwargs, teacher_chat_template_kwargs: as in `distill_step`.
    check_teacher_tokenizer: compare each served teacher's tokenizer with `tokenizer` before training (on rank 0 in
        distributed runs). A difference is an error; a server that cannot be asked is a warning.
    teacher_device: optional device for a frozen or moving-average `SelfTeacher` copy (for example `"cuda:1"` to hold
        the self-teacher on a second GPU).
    sync_sampler_steps: optional interval (in optimizer steps) for pushing updated student weights to a served
        `sampler` (`SGLangServer` or `VLLMServer`). Off by default (`None`).
    sampler_sync: optional `WeightSync` instance for custom weight-sync settings (`mode`, `staging_dir`, `lora_name`,
        `sync_on_start`, multiple servers). Overrides `sync_sampler_steps`.
    """

    def __init__(
        self,
        model,
        args: TrainingArguments,
        train_dataset,
        tokenizer,
        method: Method | str,
        teacher=None,
        sampler=None,
        reward_fn=None,
        disable_dropout_in_model: bool = True,
        max_completion_length: int = 64,
        max_prompt_length: int | None = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        num_generations: int = 1,
        stop_token_ids: list[int] | None = None,
        chat_template_kwargs: dict | None = None,
        teacher_chat_template_kwargs: dict | None = None,
        check_teacher_tokenizer: bool = True,
        teacher_device=None,
        sync_sampler_steps: int | None = None,
        sampler_sync: WeightSync | None = None,
        **kwargs,
    ):
        args.remove_unused_columns = False  # the step needs the dataset's own columns, not model inputs
        if disable_dropout_in_model:
            disable_dropout(model)
        super().__init__(model=model, args=args, train_dataset=train_dataset, data_collator=_collate, **kwargs)
        self.method = method_registry.get(method) if isinstance(method, str) else method
        self.distill_tokenizer = tokenizer
        self.sampler, self.reward_fn = sampler, reward_fn
        self.generation = dict(
            max_completion_length=max_completion_length,
            max_prompt_length=max_prompt_length,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            num_generations=num_generations,
            stop_token_ids=stop_token_ids,
            chat_template_kwargs=chat_template_kwargs,
            teacher_chat_template_kwargs=teacher_chat_template_kwargs,
        )
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        if self.method.teacher == "self":
            if teacher is not None:
                raise ValueError(f"method {self.method.name!r} teaches itself; do not pass a teacher")
            target_device = teacher_device
            if (
                target_device is None
                and self.method.self_teacher != "live"
                and (getattr(self, "is_fsdp_enabled", False) or getattr(self, "is_deepspeed_enabled", False))
            ):
                target_device = args.device
            teacher = SelfTeacher(
                self.model,
                pad_id,
                tokenizer.eos_token_id,
                kind=self.method.self_teacher,
                update_rate=self.method.teacher_update_rate,
                sync_steps=self.method.teacher_sync_steps,
                device=target_device,
            )
        elif self.method.teacher == "routed" and isinstance(teacher, dict):
            teacher = Router(teacher)
        elif teacher is None:
            raise ValueError(f"method {self.method.name!r} needs a teacher")
        self.teacher = teacher
        if self.args.n_gpu > 1:
            # Never wrap in legacy nn.DataParallel: it collides with a teacher on cuda:1 and breaks single-row
            # rollouts. Multi-GPU data-parallel training goes through torchrun / accelerate (DDP, FSDP, DeepSpeed).
            self.args._n_gpu = 1
            self._train_batch_size = self.args.train_batch_size
            if not _teacher_on_other_device(self.teacher, self.args.device):
                warnings.warn(
                    "nn.DataParallel is disabled in NanoDistillationTrainer; launch with `torchrun` or "
                    "`accelerate launch` to train across multiple GPUs.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        to_check = list(teacher.teachers.items()) if isinstance(teacher, Router) else [("the teacher", teacher)]
        if sampler is not None:
            to_check.append(("the sampler", sampler))
        checked_urls: set[str] = set()
        for name, scorer in to_check if check_teacher_tokenizer and self.is_world_process_zero() else ():
            if hasattr(scorer, "tokenize"):
                url = getattr(scorer, "base_url", None)
                if url is not None and url in checked_urls:
                    continue
                if url is not None:
                    checked_urls.add(url)
                try:
                    check_tokenizer(scorer, tokenizer)
                except ServerError as error:
                    warnings.warn(
                        f"the tokenizer of {name} could not be compared with the student's: {error}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
        self._distill_metrics = defaultdict(list)
        self.add_callback(_TeacherSync(self))
        if sampler_sync is not None and sampler is None:
            raise ValueError("sampler_sync requires a served sampler")
        if sync_sampler_steps is not None and sampler is None:
            raise ValueError("sync_sampler_steps requires a served sampler (SGLangServer or VLLMServer)")
        owns_syncer = False
        if sampler_sync is None and sync_sampler_steps is not None:
            sampler_sync = WeightSync(sampler, sync_steps=sync_sampler_steps)
            owns_syncer = True
        self.sampler_sync = sampler_sync
        if self.sampler_sync is not None:
            self.add_callback(_SamplerSync(self, owns_syncer=owns_syncer))

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if isinstance(self.teacher, SelfTeacher) and self.teacher.kind == "live":
            self.teacher.bind(model)
        loss, metrics = distill_step(
            model,
            self.distill_tokenizer,
            inputs["rows"],
            self.method,
            teacher=self.teacher,
            sampler=self.sampler,
            reward_fn=self.reward_fn,
            **self.generation,
        )
        for key, value in metrics.items():
            self._distill_metrics[key].append(value)
        return (loss, None) if return_outputs else loss

    def log(self, logs, *args, **kwargs):
        if self._distill_metrics:
            logs = {
                **logs,
                **{
                    f"distill/{key}": sum(values) / len(values)
                    for key, values in self._distill_metrics.items()
                    if key != "loss"
                },
            }
            self._distill_metrics.clear()
        return super().log(logs, *args, **kwargs)
