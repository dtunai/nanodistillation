"""Time and peak GPU memory of the vocabulary loss: CUDA kernels vs. PyTorch reference, forward and backward.

Requires an NVIDIA GPU and `nanodistillation[cuda12]` or `nanodistillation[cuda13]`:

    python examples/bench_kernels.py
    python examples/bench_kernels.py --rows 1024 --dtype bfloat16
"""

from __future__ import annotations

import argparse
import os

import torch

from nanodistillation import kernels

VOCABULARIES = (32_000, 151_936, 248_320)
ALPHAS = (0.0, 0.5)


def measure(mode: str, rows: int, vocabulary: int, alpha: float, dtype: torch.dtype, iters: int) -> dict:
    os.environ["NANODISTILLATION_KERNELS"] = mode
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(0)
    student = torch.randn(rows, vocabulary, device=device, dtype=dtype, generator=generator).requires_grad_(True)
    teacher = torch.randn(rows, vocabulary, device=device, dtype=dtype, generator=generator)

    # Warm up and compile/load NVRTC module before timing.
    kernels.dense_divergence(student, teacher, alpha).sum().backward()
    student.grad = None
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    fwd_ms = bwd_ms = 0.0
    last_loss = 0.0

    for _ in range(iters):
        student.grad = None
        t0, t1, t2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        t0.record()
        loss = kernels.dense_divergence(student, teacher, alpha)
        t1.record()
        loss.sum().backward()
        t2.record()
        torch.cuda.synchronize()
        fwd_ms += t0.elapsed_time(t1)
        bwd_ms += t1.elapsed_time(t2)
        last_loss = float(loss.mean())

    peak_extra = torch.cuda.max_memory_allocated(device) - baseline
    del student, teacher, loss
    torch.cuda.empty_cache()
    return {
        "forward_ms": fwd_ms / iters,
        "backward_ms": bwd_ms / iters,
        "peak_mb": peak_extra / (1024**2),
        "loss": last_loss,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CUDA vocabulary loss kernels against PyTorch on GPU.")
    parser.add_argument("--rows", type=int, default=512, help="Number of token positions (B * T).")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--iters", type=int, default=10, help="Timed iterations per configuration.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not detected. Run this benchmark on a machine with an NVIDIA GPU.")

    status = kernels.status()
    if status["cuda"] != "cuda":
        raise SystemExit(
            f"CUDA kernels are not active ({status['cuda_reason']}). "
            'Install `pip install "nanodistillation[cuda12]"` (or `cuda13`).'
        )

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    gpu_name = torch.cuda.get_device_name(torch.cuda.current_device())
    print(f"{gpu_name} | {args.rows} rows, {args.dtype}, {args.iters} iters")
    print("peak is extra GPU memory above the student and teacher logit tensors (gradient included)")
    print(f"{'vocabulary':>10} {'alpha':>5} {'path':>8} {'forward':>10} {'backward':>10} {'peak':>9}   mean loss")
    for vocabulary in VOCABULARIES:
        for alpha in ALPHAS:
            for mode, label in (("cuda", "kernel"), ("off", "PyTorch")):
                r = measure(mode, args.rows, vocabulary, alpha, dtype, args.iters)
                print(
                    f"{vocabulary:>10} {alpha:>5} {label:>8} {r['forward_ms']:>8.2f}ms {r['backward_ms']:>8.2f}ms "
                    f"{r['peak_mb']:>7.0f}MB   {r['loss']:.6f}"
                )


if __name__ == "__main__":
    main()
