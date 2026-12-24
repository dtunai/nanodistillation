"""Time and peak memory of the loss over the vocabulary: the kernels against the PyTorch path, forward and backward,
on the CPU with at most two threads. Each measurement runs in a process of its own, so that its peak is its own. Run
from the repository folder:

    .venv/bin/python examples/bench_kernels.py
"""

import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

ROWS, VOCABULARIES, ALPHAS, THREADS = 256, (32_000, 152_000), (0.0, 0.5), 2


def peak_bytes() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def measure(mode: str, vocabulary: int, alpha: float) -> None:
    os.environ["NANODISTILLATION_KERNELS"] = mode
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import torch

    from nanodistillation import kernels

    torch.set_num_threads(THREADS)
    generator = torch.Generator().manual_seed(0)
    student = torch.randn(ROWS, vocabulary, generator=generator).requires_grad_(True)
    teacher = torch.randn(ROWS, vocabulary, generator=generator)
    small = torch.randn(2, 8).requires_grad_(True)
    kernels.dense_divergence(small, torch.randn(2, 8), alpha).sum().backward()  # build or load before the clock starts
    before, start = peak_bytes(), time.perf_counter()
    loss = kernels.dense_divergence(student, teacher, alpha)
    middle = time.perf_counter()
    loss.sum().backward()
    end = time.perf_counter()
    print(
        json.dumps(
            {
                "forward": middle - start,
                "backward": end - middle,
                "peak": peak_bytes() - before,
                "loss": float(loss.mean()),
                "gradient": float(student.grad.abs().sum()),
            }
        )
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        measure(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]))
    else:
        print(
            f"{ROWS} rows, {THREADS} threads, float32; peak is the memory taken on top of the two tensors of logits, the gradient included"
        )
        print(f"{'vocabulary':>10} {'alpha':>5} {'path':>8} {'forward':>9} {'backward':>9} {'peak':>9}   mean loss")
        for vocabulary in VOCABULARIES:
            for alpha in ALPHAS:
                for mode, label in (("c", "kernel"), ("off", "PyTorch")):
                    out = subprocess.run(
                        [sys.executable, __file__, mode, str(vocabulary), str(alpha)],
                        capture_output=True,
                        text=True,
                        check=True,
                    ).stdout
                    r = json.loads(out.strip().splitlines()[-1])
                    print(
                        f"{vocabulary:>10} {alpha:>5} {label:>8} {r['forward']:>8.2f}s {r['backward']:>8.2f}s {r['peak'] / 2**20:>7.0f}MB   {r['loss']:.6f}"
                    )
