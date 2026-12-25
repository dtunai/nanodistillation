"""On-policy distillation on GPU(s) with both student and teacher loaded in this process.

Supports full-vocabulary recipes (`gkd`) that use the fused CUDA vocabulary loss kernels, as well as sparse recipes
(`opd`, `opd_topk`, `opd_student_topk`, `iw_opd`).

Single GPU (both models on cuda:0) or 2 GPUs (automatically places student on cuda:0 and teacher on cuda:1):

    python examples/distill_local_gpu.py --student Qwen/Qwen3-1.7B --teacher Qwen/Qwen3-4B --method gkd

Large teacher sharded across multiple GPUs with `device_map="auto"`:

    python examples/distill_local_gpu.py --student Qwen/Qwen3-1.7B --teacher Qwen/Qwen3-14B --teacher-device auto

Multi-GPU data-parallel training with `torchrun` (each rank trains on its own GPU):

    torchrun --nproc_per_node=4 examples/distill_local_gpu.py \
        --student Qwen/Qwen3-1.7B --teacher Qwen/Qwen3-4B --method gkd
"""

from __future__ import annotations

import argparse

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments

import nanodistillation as nd
from nanodistillation import NanoDistillationTrainer, kernels
from nanodistillation.backends import LocalModel
from nanodistillation.distributed import dist_info
from nanodistillation.step import end_token_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="On-policy distillation with a local GPU teacher.")
    parser.add_argument("--student", default="Qwen/Qwen3-1.7B", help="Hugging Face student model id or path.")
    parser.add_argument("--teacher", default="Qwen/Qwen3-4B", help="Hugging Face teacher model id or path.")
    parser.add_argument(
        "--method",
        choices=("gkd", "opd", "opd_topk", "opd_student_topk", "iw_opd"),
        default="gkd",
        help="Distillation recipe.",
    )
    parser.add_argument(
        "--student-device",
        default=None,
        help='Student device ("cuda:0", "auto" for device_map="auto"). Default: managed by Trainer / torchrun.',
    )
    parser.add_argument(
        "--teacher-device",
        default=None,
        help='Teacher device ("cuda:1", "auto" for device_map="auto"). Default: cuda:1 if >=2 GPUs (single-proc), else local rank.',
    )
    parser.add_argument("--dataset", default="openai/gsm8k", help="Hugging Face dataset name.")
    parser.add_argument("--dataset-config", default="main", help="Dataset configuration name.")
    parser.add_argument("--split", default="train", help="Dataset split.")
    parser.add_argument("--max-samples", type=int, default=1024, help="Cap dataset size (0 for full split).")
    parser.add_argument("--output-dir", default="outputs/distill-local", help="Checkpoint output directory.")
    parser.add_argument("--max-steps", type=int, default=100, help="Optimizer steps.")
    parser.add_argument("--batch-size", type=int, default=2, help="Per-GPU train batch size.")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps.")
    parser.add_argument("--lr", type=float, default=2e-5, help="Peak learning rate.")
    parser.add_argument("--max-prompt-length", type=int, default=512)
    parser.add_argument("--max-completion-length", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--gradient-checkpointing", action="store_true", default=True)
    parser.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def load_prompts(name: str, config: str | None, split: str, max_samples: int):
    ds = load_dataset(name, config, split=split)
    if max_samples > 0:
        ds = ds.select(range(min(max_samples, len(ds))))

    def to_prompt(row):
        text = row["question"] if "question" in row else row["prompt"]
        prompt = text if isinstance(text, list) else [{"role": "user", "content": str(text)}]
        return {"prompt": prompt}

    return ds.map(to_prompt, remove_columns=ds.column_names)


def load_model(model_id: str, dtype: torch.dtype, device: str | None, trust_remote_code: bool):
    if device == "auto":
        return AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype, device_map="auto", trust_remote_code=trust_remote_code
        )
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, trust_remote_code=trust_remote_code)
    return model.to(device) if device is not None else model


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not detected. Run this example on a machine with NVIDIA GPU(s).")
    rank, local_rank, world_size = dist_info()
    if world_size > 1 and args.student_device == "auto":
        raise SystemExit(
            "--student-device auto (device_map='auto') cannot be combined with torchrun DDP; use FSDP or single-process."
        )
    use_bf16 = torch.cuda.is_bf16_supported()
    # With fp16=True (GPUs without bfloat16), keep trainable student weights in float32 for GradScaler.
    student_dtype = torch.bfloat16 if use_bf16 else torch.float32
    teacher_dtype = torch.bfloat16 if use_bf16 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(args.student, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.teacher_device is not None:
        teacher_device = args.teacher_device
    elif world_size == 1 and torch.cuda.device_count() >= 2 and args.student_device != "auto":
        teacher_device = "cuda:1"
    else:
        teacher_device = f"cuda:{local_rank}"

    student_device = args.student_device
    if student_device is None and world_size == 1:
        student_device = "cuda:0"

    student = load_model(args.student, student_dtype, student_device, args.trust_remote_code)
    teacher_model = load_model(args.teacher, teacher_dtype, teacher_device, args.trust_remote_code)
    teacher_model.requires_grad_(False).eval()
    teacher = LocalModel(teacher_model, tokenizer.pad_token_id, end_token_ids(tokenizer, teacher_model))

    dataset = load_prompts(args.dataset, args.dataset_config or None, args.split, args.max_samples)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(args.max_steps // 20, 1),
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
        ddp_find_unused_parameters=False,
        logging_steps=1,
        save_strategy="steps",
        save_steps=max(args.max_steps // 2, 1),
        report_to=[],
    )

    if rank == 0:
        print(
            f"Distilling {args.student} from local {args.teacher} ({teacher_device}) with {args.method!r} "
            f"across {world_size} process(es) | kernels: {kernels.status()['cuda']}"
        )

    trainer = NanoDistillationTrainer(
        student,
        training_args,
        dataset,
        tokenizer,
        nd.get(args.method),
        teacher=teacher,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
    )
    trainer.train()
    # Call save_model on every rank so collective state_dict gathers (FSDP/DeepSpeed) do not deadlock.
    trainer.save_model(args.output_dir)
    if rank == 0:
        tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
