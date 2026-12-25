"""On-policy distillation on GPU(s) from a real SGLang or vLLM teacher server.

Launch a teacher server first (on dedicated GPUs or another node):

    # SGLang (supports opd, opd_topk, opd_student_topk, iw_opd)
    CUDA_VISIBLE_DEVICES=1 python -m sglang.launch_server --model-path Qwen/Qwen3-8B --port 30000

    # Or vLLM (supports opd, opd_topk, iw_opd)
    CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3-8B --port 8001 --max-logprobs 64

Then run on 1 GPU:

    CUDA_VISIBLE_DEVICES=0 python examples/opd_served_teacher.py \
        --student Qwen/Qwen3-1.7B --backend sglang --teacher-url http://localhost:30000 --method opd_topk

Or across multiple GPUs with DDP (pass comma-separated --teacher-url values to spread ranks across replicas):

    CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 examples/opd_served_teacher.py \
        --student Qwen/Qwen3-1.7B --backend sglang --teacher-url http://localhost:30000 --method opd_topk

Or with FSDP:

    torchrun --nproc_per_node=4 examples/opd_served_teacher.py \
        --student Qwen/Qwen3-8B --backend sglang --teacher-url http://localhost:30000 \
        --fsdp "full_shard auto_wrap"

Optional fast served rollouts + automatic weight sync (student sampled from a dedicated SGLang/vLLM server instead
of Hugging Face `model.generate`, with weights synced every `--sync-sampler-steps` steps):

    # Dedicated student rollout server (SGLang with admin key for weight reload)
    SGLANG_ADMIN_API_KEY=sync-secret CUDA_VISIBLE_DEVICES=2 python -m sglang.launch_server \
        --model-path Qwen/Qwen3-1.7B --port 30001

    CUDA_VISIBLE_DEVICES=0 python examples/opd_served_teacher.py \
        --student Qwen/Qwen3-1.7B --backend sglang --teacher-url http://localhost:30000 \
        --sampler-url http://localhost:30001 --sampler-backend sglang \
        --sampler-admin-api-key sync-secret --sync-sampler-steps 1
"""

from __future__ import annotations

import argparse
import os

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments

import nanodistillation as nd
from nanodistillation import NanoDistillationTrainer, WeightSync
from nanodistillation.backends import SGLangServer, VLLMServer
from nanodistillation.distributed import dist_info


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="On-policy distillation on GPU(s) from a served teacher.")
    parser.add_argument("--student", default="Qwen/Qwen3-1.7B", help="Hugging Face student model id or path.")
    parser.add_argument("--backend", choices=("sglang", "vllm"), default="sglang", help="Teacher server backend.")
    parser.add_argument(
        "--teacher-url",
        default="http://localhost:30000",
        help="Teacher server base URL, or comma-separated URLs assigned round-robin across local ranks.",
    )
    parser.add_argument(
        "--sampler-url",
        default=None,
        help="Optional served student rollout URL (or comma-separated URLs) for fast SGLang/vLLM generation.",
    )
    parser.add_argument("--sampler-backend", choices=("sglang", "vllm"), default="sglang")
    parser.add_argument(
        "--sampler-admin-api-key",
        default=os.environ.get("SGLANG_ADMIN_API_KEY"),
        help="Admin API key for SGLang /update_weights_from_disk (defaults to $SGLANG_ADMIN_API_KEY).",
    )
    parser.add_argument(
        "--sync-sampler-steps",
        type=int,
        default=1,
        help="Optimizer steps between syncing student weights to --sampler-url (used only when --sampler-url is set).",
    )
    parser.add_argument(
        "--sync-mode",
        choices=("auto", "disk", "lora", "nccl"),
        default="auto",
        help="Weight-sync transport for --sampler-url.",
    )
    parser.add_argument(
        "--sync-staging-dir",
        default=None,
        help="Optional shared directory for disk/lora weight sync (defaults to /dev/shm when writable).",
    )
    parser.add_argument(
        "--method",
        choices=("opd", "opd_topk", "opd_student_topk", "iw_opd"),
        default="opd_topk",
        help="Distillation recipe.",
    )
    parser.add_argument("--dataset", default="openai/gsm8k", help="Hugging Face dataset name.")
    parser.add_argument("--dataset-config", default="main", help="Dataset configuration name.")
    parser.add_argument("--split", default="train", help="Dataset split.")
    parser.add_argument("--max-samples", type=int, default=1024, help="Cap dataset size (0 for full split).")
    parser.add_argument("--output-dir", default="outputs/opd-served", help="Checkpoint output directory.")
    parser.add_argument("--max-steps", type=int, default=100, help="Optimizer steps.")
    parser.add_argument("--batch-size", type=int, default=2, help="Per-GPU train batch size.")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps.")
    parser.add_argument("--lr", type=float, default=2e-5, help="Peak learning rate.")
    parser.add_argument("--max-prompt-length", type=int, default=512)
    parser.add_argument("--max-completion-length", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--num-generations", type=int, default=1)
    parser.add_argument("--fsdp", default="", help='Optional FSDP strategy, e.g. "full_shard auto_wrap".')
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


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not detected. Run this example on a machine with NVIDIA GPU(s).")
    rank, local_rank, world_size = dist_info()
    use_bf16 = torch.cuda.is_bf16_supported()
    # With fp16=True (GPUs without bfloat16), keep trainable weights in float32 so GradScaler can unscale gradients.
    student_dtype = torch.bfloat16 if use_bf16 else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.student, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    student = AutoModelForCausalLM.from_pretrained(
        args.student, dtype=student_dtype, trust_remote_code=args.trust_remote_code
    )

    urls = [u.strip() for u in args.teacher_url.split(",") if u.strip()]
    teacher_url = urls[local_rank % len(urls)]
    teacher = SGLangServer(teacher_url) if args.backend == "sglang" else VLLMServer(teacher_url)

    sampler = None
    sampler_sync = None
    if args.sampler_url:
        sampler_urls = [u.strip() for u in args.sampler_url.split(",") if u.strip()]
        sampler_url = sampler_urls[local_rank % len(sampler_urls)]
        sampler = (
            SGLangServer(sampler_url, admin_api_key=args.sampler_admin_api_key)
            if args.sampler_backend == "sglang"
            else VLLMServer(sampler_url)
        )
        sampler_sync = WeightSync(
            sampler,
            mode=args.sync_mode,
            sync_steps=args.sync_sampler_steps,
            staging_dir=args.sync_staging_dir,
        )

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
        fsdp=args.fsdp or None,
        ddp_find_unused_parameters=False,
        logging_steps=1,
        save_strategy="steps",
        save_steps=max(args.max_steps // 2, 1),
        report_to=[],
    )

    if rank == 0:
        precision = "bf16" if use_bf16 else "fp16"
        print(
            f"Distilling {args.student} with {args.method!r} from {args.backend} ({args.teacher_url}) "
            f"across {world_size} GPU(s) ({precision})"
        )

    trainer = NanoDistillationTrainer(
        student,
        training_args,
        dataset,
        tokenizer,
        nd.get(args.method),
        teacher=teacher,
        sampler=sampler,
        sampler_sync=sampler_sync,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        num_generations=args.num_generations,
    )
    try:
        trainer.train()
        # Call save_model on every rank so FSDP/DeepSpeed collective state_dict gathers do not deadlock.
        trainer.save_model(args.output_dir)
        if rank == 0:
            tokenizer.save_pretrained(args.output_dir)
    finally:
        if sampler_sync is not None:
            sampler_sync.close()


if __name__ == "__main__":
    main()
