"""Try the library on a laptop: a tiny random student learns from a tiny random teacher that is served behind a
fake SGLang-shaped server. Nothing is downloaded. Run from the repository folder:

    .venv/bin/python examples/try_on_cpu.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

import torch

import nanodistillation as nd
from conftest import EOS, PAD, make_model, make_tokenizer  # the tiny model and tokenizer the tests use
from nanodistillation.backends import LocalModel, SGLangServer
from nanodistillation.testing import FakeServer

torch.manual_seed(0)
student, teacher, tokenizer = make_model(0), make_model(1), make_tokenizer()
with torch.no_grad():
    teacher.transformer.wte.weight.mul_(6.0)  # a sharper teacher, so that there is something to learn
rows = [{"prompt": "w5 w9 w11"}, {"prompt": "w7 w8"}, {"prompt": "w30 w31"}, {"prompt": "w12 w13 w14"}]


def gap(model) -> float:
    """Exact reverse KL between student and teacher on fresh student samples: the thing every method here lowers."""
    torch.manual_seed(123)
    with torch.no_grad():
        loss, _ = nd.distill_step(
            model,
            tokenizer,
            rows * 16,
            nd.get("gkd", alpha=1.0),
            teacher=LocalModel(teacher, PAD, EOS),
            max_completion_length=6,
        )
    return float(loss)


with FakeServer(teacher, PAD, EOS) as server:
    served_teacher = SGLangServer(server.base_url)
    # (method, samples per step): the sampled-token methods estimate the reverse KL from one token per position,
    # so they need many more samples per step than the methods that compare whole distributions.
    for name, samples in (("opd_topk", 4), ("opd", 4), ("opd", 64), ("iw_opd", 64)):
        torch.manual_seed(0)
        model = make_model(0)
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
        before = gap(model)
        for _ in range(80):
            loss, metrics = nd.distill_step(
                model, tokenizer, rows * (samples // 4), nd.get(name), teacher=served_teacher, max_completion_length=6
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(
            f"{name:9s} {samples:3d} samples a step: reverse KL to the teacher {before:.3f} -> {gap(model):.3f} after 80 steps"
        )
