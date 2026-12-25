"""On-policy self-distillation (`sdft`, `sdft_paper`, `opsd`, `sdpo`, `sdpo_paper`) on GPU(s).

The student teaches itself on `openai/gsm8k` using the reference solution as `privileged_context` (for SDFT/OPSD)
or exact-answer verification across sibling rollouts (for SDPO).

Single GPU:

    python examples/self_distill_gpu.py --model Qwen/Qwen3-1.7B --method sdft

2 GPUs (student on cuda:0, frozen/EMA self-teacher copy on cuda:1):

    python examples/self_distill_gpu.py --model Qwen/Qwen3-1.7B --method sdft_paper --teacher-device cuda:1

Multi-GPU DDP (`sdpo` with 4 sibling generations per prompt):

    torchrun --nproc_per_node=4 examples/self_distill_gpu.py \
        --model Qwen/Qwen3-1.7B --method sdpo --num-generations 4

Multi-GPU FSDP (pass `--teacher-device cpu` if an unsharded self-teacher copy does not fit on one GPU):

    torchrun --nproc_per_node=4 examples/self_distill_gpu.py \
        --model Qwen/Qwen3-8B --method sdft --fsdp "full_shard auto_wrap"
"""

from __future__ import annotations

import argparse
import re

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments

import nanodistillation as nd
from nanodistillation import NanoDistillationTrainer
from nanodistillation.distributed import dist_info

_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_HASH_RE = re.compile(r"####\s*([-+]?[\d,]+(?:\.\d+)?)")
_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def _extract_answer(text: str) -> str | None:
    if match := _HASH_RE.search(text):
        return match.group(1).replace(",", "").strip()
    if matches := _BOXED_RE.findall(text):
        return matches[-1].replace(",", "").strip()
    if numbers := _NUM_RE.findall(text):
        return numbers[-1].replace(",", "").strip()
    return None


def gsm8k_reward(rows: list[dict], completions: list[str]) -> list[float]:
    """Exact-match verifier for GSM8K numeric answers."""
    rewards = []
    for row, completion in zip(rows, completions, strict=True):
        gold = row.get("gold_answer")
        pred = _extract_answer(completion)
        rewards.append(1.0 if gold is not None and pred == gold else 0.0)
    return rewards


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="On-policy self-distillation on GPU(s).")
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B", help="Hugging Face model id or path.")
    parser.add_argument(
        "--method",
        choices=("sdft", "sdft_paper", "opsd", "sdpo", "sdpo_paper"),
        default="sdft",
        help="Self-distillation recipe.",
    )
    parser.add_argument(
        "--teacher-device",
        default=None,
        help='Optional device for the frozen/EMA self-teacher copy (e.g. "cuda:1" on a 2-GPU node).',
    )
    parser.add_argument("--dataset", default="openai/gsm8k")
    parser.add_argument("--dataset-config", default="main")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-samples", type=int, default=1024, help="Cap dataset size (0 for full split).")
    parser.add_argument("--output-dir", default="outputs/self-distill")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2, help="Per-GPU train batch size.")
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-prompt-length", type=int, default=512)
    parser.add_argument("--max-completion-length", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--num-generations",
        type=int,
        default=None,
        help="Rollouts per prompt (defaults to 4 for sdpo/sdpo_paper, 1 otherwise).",
    )
    parser.add_argument("--fsdp", default="", help='Optional FSDP strategy, e.g. "full_shard auto_wrap".')
    parser.add_argument("--gradient-checkpointing", action="store_true", default=True)
    parser.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def load_gsm8k(name: str, config: str | None, split: str, max_samples: int):
    ds = load_dataset(name, config, split=split)
    if max_samples > 0:
        ds = ds.select(range(min(max_samples, len(ds))))

    def format_row(row):
        answer = row["answer"]
        return {
            "prompt": [
                {
                    "role": "user",
                    "content": f"{row['question']}\nShow your reasoning and end with #### followed by the final number.",
                }
            ],
            "privileged_context": answer,
            "gold_answer": _extract_answer(answer),
        }

    return ds.map(format_row, remove_columns=ds.column_names)


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not detected. Run this example on a machine with NVIDIA GPU(s).")
    rank, _, world_size = dist_info()
    use_bf16 = torch.cuda.is_bf16_supported()
    # With fp16=True (GPUs without bfloat16), keep trainable weights in float32 so GradScaler can unscale gradients.
    model_dtype = torch.bfloat16 if use_bf16 else torch.float32
    method = nd.get(args.method)
    num_generations = args.num_generations if args.num_generations is not None else (4 if method.needs_reward else 1)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=model_dtype, trust_remote_code=args.trust_remote_code
    )
    dataset = load_gsm8k(args.dataset, args.dataset_config or None, args.split, args.max_samples)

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
        print(
            f"Self-distilling {args.model} with {args.method!r} across {world_size} GPU(s) "
            f"(num_generations={num_generations}, teacher_device={args.teacher_device or 'same'})"
        )

    trainer = NanoDistillationTrainer(
        model,
        training_args,
        dataset,
        tokenizer,
        method,
        reward_fn=gsm8k_reward if method.needs_reward else None,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        num_generations=num_generations,
        teacher_device=args.teacher_device,
    )
    trainer.train()
    # Call save_model on every rank so FSDP/DeepSpeed collective state_dict gathers do not deadlock.
    trainer.save_model(args.output_dir)
    if rank == 0:
        tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
