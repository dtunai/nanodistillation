"""The kernels must equal the PyTorch code they stand for, in value and in gradient.

A test that takes `device` runs on the CPU with the C kernels and, under the marker `cuda`, on an NVIDIA GPU with the
CUDA kernels. Both are forced, so a kernel that cannot be built is an error here and not a silent comparison of
PyTorch with itself.

Without a GPU the CUDA build is checked in four other ways, in the last part of this file. The real nd_cuda.cu is
compiled for the CPU with CUDA's names defined by tests/kernels/cuda_on_cpu.cpp; a block is then played by host
threads, one after another in several orders and really at once, also under ThreadSanitizer; the Python that launches
the kernels is run against that stand-in; and clang's CUDA mode checks the text that NVRTC would be given.

Tolerance: a float32 kernel is within 5e-6 * (1 + |x|) of the PyTorch code run in float64, a float64 kernel within
1e-12 * (1 + |x|). Measured on the C build: 3e-7 and 2e-14. (PyTorch's own float32 path is 2.5e-5 from its float64
path on the same inputs, which is why a comparison of the two float32 paths is given 1e-4.)
"""

import ctypes
import math
import os
import re
import shutil
import subprocess
import threading
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

import nanodistillation as nd
from conftest import EOS, PAD
from nanodistillation import kernels
from nanodistillation.backends import LocalModel
from nanodistillation.kernels import _c, _cuda
from nanodistillation.objectives import Objective, divergence
from nanodistillation.signals import TeacherSignal

ALPHAS = (0.0, 0.1, 0.5, 0.9, 1.0)
VOCABS = (1, 2, 7, 48, 1000, 50000)
TOL = {torch.float32: 5e-6, torch.float64: 1e-12}
SOURCES = Path(kernels.__file__).parent
STAND_IN = Path(__file__).parent / "cuda_on_cpu.cpp"


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def device(request, monkeypatch):
    if request.param == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("no CUDA device")
        pytest.importorskip("cuda.core")
    elif _c.compiler() is None:
        pytest.skip("no C compiler")
    monkeypatch.setenv("NANODISTILLATION_KERNELS", "c" if request.param == "cpu" else "cuda")
    return torch.device(request.param)


def logits(n, v, seed, dtype=torch.float32, device="cpu", scale=3.0):
    generator = torch.Generator().manual_seed(seed)
    return (scale * torch.randn(n, v, generator=generator, dtype=torch.float64)).to(dtype).to(device)


def reference(s, t, alpha, cap=None, temperature=1.0):
    """The PyTorch code, in float64."""
    return divergence(
        torch.log_softmax(s.double() / temperature, -1), torch.log_softmax(t.double() / temperature, -1), alpha, cap
    )


def terms(s, t, alpha, temperature=1.0):
    """Each vocabulary entry's term of the divergence, before any cap, in float64."""
    ls, lt = torch.log_softmax(s.double() / temperature, -1), torch.log_softmax(t.double() / temperature, -1)
    if alpha == 0.0:
        return lt.exp() * (lt - ls)
    if alpha == 1.0:
        return ls.exp() * (ls - lt)
    mixture = torch.logsumexp(torch.stack([ls + math.log1p(-alpha), lt + math.log(alpha)]), 0)
    return (1 - alpha) * ls.exp() * (ls - mixture) + alpha * lt.exp() * (lt - mixture)


def clear_cap(s, t, alpha, temperature=1.0):
    """A cap that cuts off about a tenth of the terms and lies in the widest gap between them, so that float32 and
    float64 cap the same entries. With too few distinct terms, a cap above all of them."""
    values = terms(s, t, alpha, temperature).flatten().sort().values
    top = values[max(0, min(len(values) - 2, int(0.9 * (len(values) - 1)))) :]
    gaps = top[1:] - top[:-1]
    if len(gaps) == 0 or float(gaps.max()) < 1e-6:
        return float(values[-1]) + 1.0
    i = int(gaps.argmax())
    return float((top[i] + top[i + 1]) / 2)


def close(got, want, tol):
    got, want = got.cpu().double(), want.cpu().double()
    return bool(((got - want).abs() <= tol * (1 + want.abs())).all())


def value_and_gradient(function, s, weights):
    s = s.clone().requires_grad_(True)
    out = function(s)
    (gradient,) = torch.autograd.grad((out * weights.to(out.dtype)).sum(), s)
    return out.detach(), gradient


# ---------------------------------------------------------------------------------------------------------------
# dense_divergence against the PyTorch code
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("v", VOCABS)
def test_dense_divergence_equals_the_reference(v, dtype, device):
    n = 5
    s, t = logits(n, v, 1, dtype, device), logits(n, v, 2, dtype, device)
    weights = torch.randn(n, generator=torch.Generator().manual_seed(3), dtype=torch.float64).to(device)
    for alpha in ALPHAS:
        for temperature in (1.0, 0.7):
            for cap in (None, clear_cap(s, t, alpha, temperature)):
                got, got_grad = value_and_gradient(
                    lambda x: kernels.dense_divergence(x, t, alpha, cap, temperature), s, weights
                )
                want, want_grad = value_and_gradient(
                    lambda x: reference(x, t, alpha, cap, temperature), s.double(), weights
                )
                assert got.dtype == dtype and got.shape == (n,) and got_grad.shape == (n, v)
                assert close(got, want, TOL[dtype]), (v, alpha, temperature, cap, (got.double() - want).abs().max())
                assert close(got_grad, want_grad, TOL[dtype]), (
                    v,
                    alpha,
                    temperature,
                    cap,
                    (got_grad.double() - want_grad).abs().max(),
                )


def test_float32_agrees_with_float64(device):
    s, t = logits(4, 1000, 4, torch.float32, device), logits(4, 1000, 5, torch.float32, device)
    for alpha in ALPHAS:
        single = kernels.dense_divergence(s, t, alpha, None, 1.3)
        double = kernels.dense_divergence(s.double(), t.double(), alpha, None, 1.3)
        assert (
            single.dtype == torch.float32
            and double.dtype == torch.float64
            and close(single, double, TOL[torch.float32])
        )


def test_leading_shape_and_other_types(device):
    s, t = logits(6, 17, 6, device=device).reshape(2, 3, 17), logits(6, 17, 7, device=device).reshape(2, 3, 17)
    want = reference(s, t, 0.5)
    assert kernels.dense_divergence(s, t, 0.5).shape == (2, 3) and close(
        kernels.dense_divergence(s, t, 0.5), want, TOL[torch.float32]
    )
    views = s.transpose(0, 1), t.transpose(0, 1)  # not contiguous
    assert close(kernels.dense_divergence(*views, 0.5), want.transpose(0, 1), TOL[torch.float32])
    ids = torch.randint(0, 17, (2, 3, 4), generator=torch.Generator().manual_seed(0)).to(device)
    for dtype in (torch.bfloat16, torch.float16):  # cast to float32 first; the gradient comes back in the type given
        low = s.to(dtype).requires_grad_(True)
        loss = kernels.dense_divergence(low, t.to(dtype), 1.0)
        assert loss.dtype == torch.float32 and close(
            loss, reference(low.detach().float(), t.to(dtype).float(), 1.0), TOL[torch.float32]
        )
        loss.sum().backward()
        assert low.grad.dtype == dtype and bool(torch.isfinite(low.grad).all())
        picked = kernels.selected_logprob(low, ids)
        assert picked.dtype == torch.float32 and close(
            picked, torch.log_softmax(low.detach().double(), -1).gather(-1, ids), TOL[torch.float32]
        )


def test_minus_infinity(device):
    """Masked vocabulary entries. An entry that a distribution gives no probability adds nothing for that
    distribution, a term that is infinite counts as the largest finite number, and both are held constant, so the
    gradient is finite. The kernel and the PyTorch code agree on the loss and on the gradient."""
    inf = float("inf")
    for dtype in (torch.float32, torch.float64):
        s0, t0 = logits(3, 9, 8, dtype, device), logits(3, 9, 9, dtype, device)
        both_s, both_t = s0.clone(), t0.clone()
        both_s[:, 2] = both_t[:, 2] = -inf
        only_s, only_t, two = s0.clone(), t0.clone(), s0.clone()
        only_s[:, 4] = -inf
        only_t[:, 4] = -inf
        two[:, 4] = two[:, 5] = -inf
        for s, t in ((both_s, both_t), (only_s, t0), (s0, only_t), (two, t0)):
            for alpha in ALPHAS:
                for cap in (None, 0.05):
                    got, got_grad = value_and_gradient(
                        lambda x: kernels.dense_divergence(x, t, alpha, cap), s, torch.ones(3, device=device)
                    )
                    want, want_grad = value_and_gradient(
                        lambda x: (
                            kernels.reference_dense_divergence(x, t, alpha, cap)
                            if dtype == torch.float32
                            else divergence(torch.log_softmax(x, -1), torch.log_softmax(t, -1), alpha, cap)
                        ),
                        s,
                        torch.ones(3, device=device),
                    )
                    assert torch.allclose(got, want, rtol=1e-5, atol=1e-6), (alpha, cap, got, want)
                    assert bool(torch.isfinite(got_grad).all()) and bool(torch.isfinite(want_grad).all())
                    assert torch.allclose(got_grad, want_grad, rtol=1e-4, atol=1e-6), (alpha, cap)
        loss = kernels.dense_divergence(only_s.float(), t0.float(), 0.0)
        assert bool((loss == torch.finfo(torch.float32).max).all())  # the reference's value for an infinite forward KL
        assert bool(
            torch.isinf(kernels.dense_divergence(two.float(), t0.float(), 0.0)).all()
        )  # two such terms overflow, there as here


def test_the_mixture_keeps_the_half_that_exists(device):
    """Where one distribution gives a token no probability, the other's part of the mixture still counts: for a token
    only the student holds, `(1 - alpha) p log(1 / (1 - alpha))`; for one only the teacher holds, `alpha q log(1 / alpha)`.
    Written out by hand here, against the kernel and against the PyTorch code."""
    for dtype in (torch.float32, torch.float64):
        s, t = logits(3, 9, 26, dtype, device), logits(3, 9, 27, dtype, device)
        for hole_in_teacher in (True, False):
            holed_s, holed_t = s.clone(), t.clone()
            (holed_t if hole_in_teacher else holed_s)[:, 4] = -float("inf")
            (holed_s if hole_in_teacher else holed_t)[:, 4] = 5.0  # the other one finds that token likely
            p, q = torch.softmax(holed_s.double(), -1), torch.softmax(holed_t.double(), -1)
            for alpha in (0.1, 0.5, 0.9):
                m = (1 - alpha) * p + alpha * q
                by_hand = (
                    (1 - alpha) * torch.where(p > 0, p * (p / m).log(), 0 * p)
                    + alpha * torch.where(q > 0, q * (q / m).log(), 0 * q)
                ).sum(-1)
                one_sided = (
                    (1 - alpha) * p[:, 4] * math.log(1 / (1 - alpha))
                    if hole_in_teacher
                    else alpha * q[:, 4] * math.log(1 / alpha)
                )
                assert bool((one_sided > 1e-4).all())  # the part an entry-wise "not a number is zero" would lose
                for function in (kernels.dense_divergence, kernels.reference_dense_divergence):
                    got, grad = value_and_gradient(
                        lambda x: function(x, holed_t, alpha), holed_s, torch.ones(3, device=device)
                    )
                    assert close(got, by_hand, TOL[got.dtype]), (
                        function.__name__,
                        alpha,
                        got,
                        by_hand,
                    )  # the PyTorch code answers in float32
                    assert bool(torch.isfinite(grad).all()) and (hole_in_teacher or bool((grad[:, 4] == 0).all()))


def test_float32_where_the_mixture_would_underflow(device):
    """With logits this far apart most probabilities are below what float32 can hold. The mixture's logarithm is
    taken in log space, so such an entry adds its tiny true amount and not the largest finite number."""
    for seed in range(4):
        s, t = (
            logits(5, 400, 30 + seed, torch.float32, device, scale=40.0),
            logits(5, 400, 40 + seed, torch.float32, device, scale=40.0),
        )
        for alpha in (0.1, 0.5, 0.9):
            got, grad = value_and_gradient(
                lambda x: kernels.dense_divergence(x, t, alpha), s, torch.ones(5, device=device)
            )
            want, want_grad = value_and_gradient(
                lambda x: reference(x, t, alpha), s.double(), torch.ones(5, device=device)
            )
            assert close(got, want, TOL[torch.float32]) and close(grad, want_grad, 2e-5), (seed, alpha, got, want)


def test_the_gradient_made_in_the_forward_pass(device):
    """When a gradient will be asked for, the kernel makes it together with the loss. A second backward pass, which
    finds nothing kept, runs the kernel again, and both give the same gradient. Without gradients nothing is kept."""
    s, t = logits(6, 300, 50, device=device), logits(6, 300, 51, device=device)
    weights = torch.tensor([1.0, 0.0, -2.0, 0.5, 0.0, 3.0], device=device)
    for alpha, cap in ((0.0, None), (1.0, None), (0.5, 0.01)):
        x = s.clone().requires_grad_(True)
        loss = (kernels.dense_divergence(x, t, alpha, cap) * weights).sum()
        (first,) = torch.autograd.grad(loss, x, retain_graph=True)
        (second,) = torch.autograd.grad(loss, x)
        assert (
            torch.equal(first, second)
            and bool((first[weights == 0] == 0).all())
            and bool((first[weights != 0] != 0).any())
        )
    with torch.no_grad():
        assert not kernels.dense_divergence(s.clone().requires_grad_(True), t, 0.5).requires_grad


def test_a_cache_folder_others_can_write_to_is_not_used(tmp_path, monkeypatch):
    """A compiled library is code that will run. One is never loaded from, or left in, a folder that somebody else
    could have written to; a private folder of this process is used instead."""
    if _c.compiler() is None or not hasattr(os, "getuid"):
        pytest.skip("needs a C compiler and file permissions")
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    monkeypatch.setenv("NANODISTILLATION_CACHE", str(shared))
    built = _c.build(SOURCES / "nd_cpu.c")
    assert shared not in built.parents and list(shared.iterdir()) == []
    assert built.parent.stat().st_mode & 0o077 == 0 and built.parent.stat().st_uid == os.getuid()
    ours = tmp_path / "ours"
    monkeypatch.setenv("NANODISTILLATION_CACHE", str(ours))
    assert _c.build(SOURCES / "nd_cpu.c").parent == ours


def test_very_large_logits(device):
    for dtype in (torch.float32, torch.float64):
        for scale, offset in ((1e3, 3e4), (1e3, -3e4), (1e30, 0.0)):
            s, t = logits(4, 48, 10, dtype, device, scale) + offset, logits(4, 48, 11, dtype, device, scale) + offset
            s[0, -1] = t[1, -1] = s.max() + 50 * scale  # a row's maximum in the last place, and in the first
            s[2, 0] = t[3, 0] = s.max() + 50 * scale
            for alpha in ALPHAS:
                for temperature in (1.0, 0.7):
                    got, got_grad = value_and_gradient(
                        lambda x: kernels.dense_divergence(x, t, alpha, None, temperature),
                        s,
                        torch.ones(4, device=device),
                    )
                    want, want_grad = value_and_gradient(
                        lambda x: reference(x, t, alpha, None, temperature), s.double(), torch.ones(4, device=device)
                    )
                    assert bool(torch.isfinite(got).all()) and close(got, want, TOL[dtype]), (
                        scale,
                        offset,
                        alpha,
                        temperature,
                        got,
                        want,
                    )
                    assert close(got_grad, want_grad, TOL[dtype]), (scale, offset, alpha, temperature)


def test_gradient_identities(device):
    """Per row the gradient sums to zero over the vocabulary; a constant added to a row's logits changes nothing; the
    divergence is zero when student equals teacher and positive otherwise."""
    for dtype in (torch.float32, torch.float64):
        s, t = logits(5, 1000, 12, dtype, device), logits(5, 1000, 13, dtype, device)
        shift = torch.tensor([0.0, 1.0, -7.5, 100.0, 3.25], dtype=dtype, device=device).unsqueeze(-1)
        for alpha in ALPHAS:
            for cap in (None, clear_cap(s, t, alpha)):
                loss, gradient = value_and_gradient(
                    lambda x: kernels.dense_divergence(x, t, alpha, cap, 0.9), s, torch.ones(5, device=device)
                )
                assert float(gradient.double().sum(-1).abs().max()) <= 50 * TOL[dtype]
                moved, moved_gradient = value_and_gradient(
                    lambda x: kernels.dense_divergence(x, t, alpha, cap, 0.9), s + shift, torch.ones(5, device=device)
                )
                assert close(moved, loss, 5 * TOL[dtype]) and close(moved_gradient, gradient, 5 * TOL[dtype])
            same, same_gradient = value_and_gradient(
                lambda x: kernels.dense_divergence(x, s, alpha), s, torch.ones(5, device=device)
            )
            assert float(same.abs().max()) <= TOL[dtype] and float(same_gradient.abs().max()) <= TOL[dtype]
            assert bool((kernels.dense_divergence(s, t, alpha) > 0).all())
        assert bool((kernels.dense_divergence(s, s, 0.0) == 0).all()) and bool(
            (kernels.dense_divergence(s, s, 1.0) == 0).all()
        )


def test_gradcheck_on_the_float64_build(device):
    s, t = logits(3, 7, 14, torch.float64, device), logits(3, 7, 15, torch.float64, device)
    for alpha in ALPHAS:
        for temperature in (1.0, 0.7):
            for cap in (None, clear_cap(s, t, alpha, temperature)):
                assert (
                    cap is None or float((terms(s, t, alpha, temperature) - cap).abs().min()) > 1e-4
                )  # no kink within reach of the finite difference
                assert torch.autograd.gradcheck(
                    lambda x: kernels.dense_divergence(x, t, alpha, cap, temperature), (s.clone().requires_grad_(True),)
                )
    ids = torch.tensor([[0, 3, 3], [6, 1, 2], [5, 5, 5]], device=device)  # with tokens chosen twice and three times
    for temperature in (1.0, 0.7):
        assert torch.autograd.gradcheck(
            lambda x: kernels.selected_logprob(x, ids, temperature), (s.clone().requires_grad_(True),)
        )
    with pytest.raises(RuntimeError):  # no second derivative through the kernels
        x = s.clone().requires_grad_(True)
        (first,) = torch.autograd.grad(kernels.dense_divergence(x, t, 0.5).sum(), x, create_graph=True)
        torch.autograd.grad(first.sum(), x)


def test_masked_rows(device):
    """A row whose loss is multiplied by zero gets a gradient of exactly zero, whatever its logits are."""
    s, t = logits(4, 48, 16, device=device), logits(4, 48, 17, device=device)
    s[1] = float("nan")
    s[3, 5] = -float("inf")
    mask = torch.tensor([True, False, True, False], device=device)
    x = s.clone().requires_grad_(True)
    (kernels.dense_divergence(x, t, 1.0) * mask).sum().backward()
    assert bool((x.grad[~mask] == 0).all()) and bool(torch.isfinite(x.grad).all()) and bool((x.grad[mask] != 0).any())
    ids = torch.tensor([[1, 2], [3, 3], [4, 5], [5, 6]], device=device)
    x = s.clone().requires_grad_(True)
    (kernels.selected_logprob(x, ids) * mask.unsqueeze(-1)).sum().backward()
    assert bool((x.grad[~mask] == 0).all()) and bool(torch.isfinite(x.grad).all())


def test_a_teacher_that_needs_gradients_goes_through_pytorch(device):
    s, t = logits(2, 9, 18, device=device).requires_grad_(True), logits(2, 9, 19, device=device).requires_grad_(True)
    kernels.dense_divergence(s, t, 0.5).sum().backward()
    assert t.grad is not None and float(t.grad.abs().sum()) > 0
    with torch.no_grad():
        assert not kernels.dense_divergence(s, t, 0.5).requires_grad


# ---------------------------------------------------------------------------------------------------------------
# selected_logprob against the PyTorch code
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("v", VOCABS)
def test_selected_logprob_equals_the_reference(v, dtype, device):
    n = 5
    s = logits(n, v, 20, dtype, device)
    s[0, v // 2] = -float("inf") if v > 1 else s[0, 0]
    generator = torch.Generator().manual_seed(21)
    for k in sorted({1, 3, min(v, 100)}):
        ids = torch.randint(0, v, (n, k), generator=generator).to(device)
        if k > 1:
            ids[:, 1] = ids[:, 0]  # a token chosen twice
        weights = torch.randn(n, k, generator=generator, dtype=torch.float64).to(device)
        for temperature in (1.0, 0.7):
            got, got_grad = value_and_gradient(lambda x: kernels.selected_logprob(x, ids, temperature), s, weights)
            want, want_grad = value_and_gradient(
                lambda x: torch.log_softmax(x / temperature, -1).gather(-1, ids), s.double(), weights
            )
            assert got.dtype == dtype and got.shape == (n, k)
            assert torch.allclose(got.double(), want, rtol=TOL[dtype], atol=TOL[dtype]), (v, k, temperature)
            assert close(got_grad, want_grad, TOL[dtype]), (
                v,
                k,
                temperature,
                (got_grad.double() - want_grad).abs().max(),
            )
    big = logits(n, v, 22, dtype, device, 1e3) + 3e4
    ids = torch.randint(0, v, (n, 2), generator=generator).to(device)
    assert close(
        kernels.selected_logprob(big, ids, 0.7), torch.log_softmax(big.double() / 0.7, -1).gather(-1, ids), TOL[dtype]
    )


def test_token_ids_outside_the_vocabulary(device):
    s = logits(2, 9, 23, device=device)
    bad = torch.tensor([[0, 9], [1, 2]], device=device)
    if device.type == "cpu":
        with pytest.raises(IndexError):
            kernels.selected_logprob(s, bad)
        with pytest.raises(IndexError):
            kernels.selected_logprob(s, -bad - 1)
    else:  # the CUDA kernel does not stop to look: it reads nothing outside the row and reports the lowest number
        assert float(kernels.selected_logprob(s, bad)[0, 1]) == -torch.finfo(torch.float32).max
    with pytest.raises(ValueError):
        kernels.selected_logprob(s, torch.zeros(3, 1, dtype=torch.long, device=device))
    with pytest.raises(ValueError):
        kernels.dense_divergence(s, s[:, :5], 0.0)


# ---------------------------------------------------------------------------------------------------------------
# the objectives, the signal and the step give the same numbers with the kernels and without them
# ---------------------------------------------------------------------------------------------------------------


def test_every_objective_is_the_same_with_and_without_kernels(device, monkeypatch):
    forced = "c" if device.type == "cpu" else "cuda"
    generator = torch.Generator().manual_seed(24)
    B, T, V = 3, 5, 29
    student, teacher = (
        logits(B * T, V, 25, device=device).reshape(B, T, V),
        logits(B * T, V, 26, device=device).reshape(B, T, V),
    )
    ids = torch.randint(0, V, (B, T), generator=generator).to(device)
    mask = torch.ones(B, T, dtype=torch.bool, device=device)
    mask[1, 3:] = False
    rollout = (
        torch.log_softmax(student, -1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
        + 0.1 * torch.randn(B, T, generator=generator).to(device)
    ).detach()
    objectives = [
        Objective(mode="sampled_token"),
        Objective(mode="sampled_token", temperature=0.7),
        Objective(mode="sampled_token", advantage_clip=0.3),
        Objective(mode="sampled_token", position_weighting="iw_opd"),
        Objective(mode="sampled_token", is_clip=2.0),
        Objective(mode="student_topk", alpha=0.5, top_k=6),
        Objective(mode="student_topk", alpha=1.0, top_k=6, add_tail=False, temperature=0.7),
        Objective(mode="student_topk", alpha=0.0, top_k=100, is_clip=2.0),
        Objective(mode="teacher_topk", alpha=0.0, top_k=6),
        Objective(mode="teacher_topk", alpha=0.5, top_k=4, add_tail=False, temperature=1.5),
        *[
            Objective(mode="full_logits", alpha=alpha, pointwise_clip=cap, temperature=temperature, skip_first=1)
            for alpha in ALPHAS
            for cap in (None, 0.011)
            for temperature in (1.0, 0.7)
        ],
    ]
    for objective in objectives:
        for sparse in (False, True):
            if sparse and (objective.mode == "full_logits" or objective.temperature != 1.0):
                continue  # a served teacher gives no logits, and is asked for its log-probabilities at the temperature
            results = []
            for mode in (forced, "off"):
                monkeypatch.setenv("NANODISTILLATION_KERNELS", mode)
                signal = TeacherSignal.from_logits(
                    teacher, ids, mask, keep_logits=not sparse, top_k=V if sparse else None
                )
                x = student.clone().requires_grad_(True)
                for rollout_logprobs in (None, rollout):
                    per_token = objective.per_token(x, ids, signal, rollout_logprobs)
                    loss = objective(x, ids, signal, rollout_logprobs)
                    (gradient,) = torch.autograd.grad(loss, x)
                    results.append((per_token.detach(), loss.detach(), gradient, signal.actual_logprobs))
            half = len(results) // 2
            for with_kernels, without in zip(results[:half], results[half:]):
                for got, want in zip(with_kernels, without):
                    assert torch.allclose(got, want, rtol=1e-4, atol=2e-6), (
                        objective,
                        sparse,
                        (got - want).abs().max(),
                    )


def test_a_step_is_the_same_with_and_without_kernels(student, teacher, tokenizer, rows, device, monkeypatch):
    forced = "c" if device.type == "cpu" else "cuda"
    student, teacher = student.to(device).eval(), teacher.to(device)
    prompts = [nd.encode_prompt(tokenizer, row["prompt"]) for row in rows]
    torch.manual_seed(0)
    rollouts = LocalModel(student, PAD, EOS).sample(prompts, max_new_tokens=6)
    for name in ("opd", "gkd", "opd_topk", "iw_opd"):
        results = []
        for mode in (forced, "off"):
            monkeypatch.setenv("NANODISTILLATION_KERNELS", mode)
            student.zero_grad()
            loss, metrics = nd.distill_step(
                student, tokenizer, rows, nd.get(name), teacher=LocalModel(teacher, PAD, EOS), rollouts=rollouts
            )
            loss.backward()
            results.append(
                (
                    loss.detach(),
                    torch.cat([p.grad.flatten() for p in student.parameters() if p.grad is not None]),
                    metrics,
                )
            )
        (loss, gradient, metrics), (loss_off, gradient_off, metrics_off) = results
        assert torch.allclose(loss, loss_off, rtol=1e-4, atol=1e-6) and torch.allclose(
            gradient, gradient_off, rtol=1e-3, atol=1e-6
        ), name
        assert metrics.keys() == metrics_off.keys() and all(
            abs(metrics[key] - metrics_off[key]) < 1e-4 for key in metrics
        ), name


# ---------------------------------------------------------------------------------------------------------------
# choosing and loading a backend
# ---------------------------------------------------------------------------------------------------------------


def needs_c():
    if _c.compiler() is None:
        pytest.skip("no C compiler")


def test_status_and_the_environment_variable(monkeypatch):
    needs_c()
    s, t = logits(3, 11, 27), logits(3, 11, 28)
    monkeypatch.setenv("NANODISTILLATION_KERNELS", "auto")
    status = kernels.status()
    assert (
        status["mode"] == "auto"
        and status["cpu"] == "c"
        and "compiler" in status["cpu_reason"]
        and status["threads"] == torch.get_num_threads()
    )
    assert status["cuda"] in {"cuda", "torch"} and status["cuda_reason"]
    with_kernels = kernels.dense_divergence(s, t, 0.5)
    monkeypatch.setenv("NANODISTILLATION_KERNELS", "off")
    assert kernels.status()["cpu"] == "torch" and "off" in kernels.status()["cpu_reason"]
    assert torch.equal(kernels.dense_divergence(s, t, 0.5), kernels.reference_dense_divergence(s, t, 0.5))
    assert close(with_kernels, kernels.reference_dense_divergence(s, t, 0.5), TOL[torch.float32])
    monkeypatch.setenv("NANODISTILLATION_KERNELS", "cuda")  # only the CUDA kernels: CPU tensors use PyTorch
    assert kernels.status()["cpu"] == "torch" and torch.equal(
        kernels.dense_divergence(s, t, 0.5), kernels.reference_dense_divergence(s, t, 0.5)
    )
    monkeypatch.setenv("NANODISTILLATION_KERNELS", "fast")
    with pytest.raises(ValueError):
        kernels.dense_divergence(s, t, 0.5)


def test_without_a_compiler_pytorch_runs_with_one_warning(monkeypatch):
    monkeypatch.setattr(_c, "compiler", lambda: None)
    monkeypatch.setattr(_c, "_library", None)
    monkeypatch.setattr(_c, "_error", None)
    monkeypatch.setattr(kernels, "_warned", set())
    monkeypatch.setenv("NANODISTILLATION_KERNELS", "auto")
    s, t = logits(3, 11, 29), logits(3, 11, 30)
    with pytest.warns(RuntimeWarning, match="using PyTorch instead") as caught:
        assert torch.equal(kernels.dense_divergence(s, t, 0.5), kernels.reference_dense_divergence(s, t, 0.5))
    assert len(caught) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a second warning would be an error here
        ids = torch.zeros(3, 1, dtype=torch.long)
        assert torch.equal(kernels.selected_logprob(s, ids), kernels.reference_selected_logprob(s, ids))
        assert torch.equal(kernels.dense_divergence(s, t, 1.0), kernels.reference_dense_divergence(s, t, 1.0))
    status = kernels.status()
    assert status["cpu"] == "torch" and "compiler" in status["cpu_reason"]
    monkeypatch.setenv("NANODISTILLATION_KERNELS", "c")
    with pytest.raises(RuntimeError, match="cannot be used"):
        kernels.dense_divergence(s, t, 0.5)


def test_a_failed_compile_falls_back_too(tmp_path, monkeypatch):
    needs_c()
    broken = tmp_path / "nd_cpu.c"
    broken.write_text("this is not C\n")
    monkeypatch.setenv("NANODISTILLATION_CACHE", str(tmp_path / "cache"))
    with pytest.raises(RuntimeError, match="could not compile"):
        _c.build(broken)
    assert list((tmp_path / "cache").iterdir()) == []  # nothing half-built is left behind


def test_two_first_uses_at_once(tmp_path, monkeypatch):
    """Builders that start together each compile into a file of their own and rename it into place."""
    needs_c()
    monkeypatch.setenv("NANODISTILLATION_CACHE", str(tmp_path))
    start, paths, errors = threading.Barrier(2), [], []

    def first_use():
        try:
            start.wait()
            paths.append(_c.build(SOURCES / "nd_cpu.c"))
        except Exception as error:
            errors.append(error)

    builders = [threading.Thread(target=first_use) for _ in range(2)]
    for builder in builders:
        builder.start()
    for builder in builders:
        builder.join()
    assert not errors and len(set(paths)) == 1 and [p.name for p in tmp_path.iterdir()] == [paths[0].name]
    built = paths[0].stat().st_mtime_ns
    assert _c.build(SOURCES / "nd_cpu.c") == paths[0] and paths[0].stat().st_mtime_ns == built  # the third use finds it
    assert hasattr(ctypes.CDLL(str(paths[0])), "nd_dense_divergence_f32")


def test_rows_split_over_threads(monkeypatch):
    """Row counts that the thread count does not divide; the rows are independent, so the bits do not change."""
    needs_c()
    monkeypatch.setenv("NANODISTILLATION_KERNELS", "c")
    before = torch.get_num_threads()
    try:
        for n in (1, 3, 5, 7):
            s, t = logits(n, 300, 31), logits(n, 300, 32)
            ids = torch.randint(0, 300, (n, 4), generator=torch.Generator().manual_seed(n))
            results = []
            for threads, floor in ((1, _c.MIN_ELEMENTS_PER_THREAD), (2, 1)):
                torch.set_num_threads(threads)
                monkeypatch.setattr(_c, "MIN_ELEMENTS_PER_THREAD", floor)
                results.append(
                    (
                        *value_and_gradient(lambda x: kernels.dense_divergence(x, t, 0.5), s, torch.ones(n)),
                        *value_and_gradient(lambda x: kernels.selected_logprob(x, ids), s, torch.ones(n, 4)),
                    )
                )
            assert all(torch.equal(one, two) for one, two in zip(*results)), n
    finally:
        torch.set_num_threads(before)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no Apple MPS device")
def test_apple_mps_tensors_use_pytorch(monkeypatch):
    monkeypatch.setenv("NANODISTILLATION_KERNELS", "auto")
    s, t = logits(3, 11, 33), logits(3, 11, 34)
    on_mps = kernels.dense_divergence(s.to("mps"), t.to("mps"), 0.5)
    assert (
        kernels._backend(s.to("mps")) is None
        and on_mps.device.type == "mps"
        and close(on_mps, reference(s, t, 0.5), 1e-4)
    )


# ---------------------------------------------------------------------------------------------------------------
# the CUDA build without a GPU
# ---------------------------------------------------------------------------------------------------------------


def cxx():
    import os

    return next(
        (name for name in (os.environ.get("CXX"), "c++", "clang++", "g++") if name and shutil.which(name.split()[0])),
        None,
    )


@pytest.fixture(scope="module")
def stand_in():
    """The real nd_cuda.cu compiled for the CPU: `nd_threads_*` and `nd_play_*` of tests/kernels/cuda_on_cpu.cpp."""
    if cxx() is None or _c.compiler() is None:
        pytest.skip("no C and C++ compiler")
    library = ctypes.CDLL(
        str(_c.build(STAND_IN, ("-O3", "-fPIC", "-shared", "-std=c++17", "-pthread", "-ffp-contract=off"), cxx()))
    )  # no fused multiply-add, as in the C build: bit for bit needs the same arithmetic
    pointer, size, real, integer = ctypes.c_void_p, ctypes.c_int64, ctypes.c_double, ctypes.c_int
    for suffix in ("f32", "f64"):
        for how, extra in (("threads", [integer]), ("play", [integer, integer, ctypes.c_uint])):
            dense = getattr(library, f"nd_{how}_dense_divergence_{suffix}")
            dense.argtypes, dense.restype = [pointer] * 5 + [size, size, real, real, integer, real] + extra, None
            selected = getattr(library, f"nd_{how}_selected_logprob_{suffix}")
            selected.argtypes, selected.restype = [pointer] * 5 + [size, size, size, real] + extra, None
    return library


def run_block(library, how, kernel, s, other, g, want_grad, *settings):
    """One kernel through the stand-in: `how` is "threads" or "play"; `other` is the teacher's logits or the ids."""
    n, v = s.shape
    shape = (n, v) if want_grad else ((n,) if kernel == "dense_divergence" else tuple(other.shape))
    out = torch.full(shape, float("nan"), dtype=s.dtype)
    address = lambda tensor: None if tensor is None else tensor.data_ptr()
    first, second = (None, out) if want_grad else (out, None)
    middle = (n, v) if kernel == "dense_divergence" else (n, v, other.shape[1])
    getattr(library, f"nd_{how}_{kernel}_{_c.SUFFIX[s.dtype]}")(
        address(s), address(other), address(g), address(first), address(second), *middle, *settings
    )
    return out


def cases(dtype):
    """(kernel, student logits, teacher logits or ids, upstream gradient, settings) for both kernels, small and awkward:
    a vocabulary smaller than a block, more chosen tokens than entries, tokens chosen twice, a masked row."""
    generator = torch.Generator().manual_seed(40)
    for n, v in ((3, 1), (3, 7), (2, 48), (3, 1000)):
        s, t = logits(n, v, 41, dtype), logits(n, v, 42, dtype)
        g = torch.randn(n, generator=generator, dtype=torch.float64).to(dtype)
        g[0] = 0.0
        for alpha, cap in ((0.0, None), (0.0, 0.01), (0.5, None), (0.9, 0.02), (1.0, None)):
            yield "dense_divergence", s, t, g, (alpha, cap or 0.0, cap is not None, 1 / 0.7)
        for k in (1, 5, 40):
            ids = torch.randint(0, v, (n, k), generator=generator)
            ids[:, -1] = ids[:, 0]
            gk = torch.randn(n, k, generator=generator, dtype=torch.float64).to(dtype)
            gk[0] = 0.0
            yield "selected_logprob", s, ids, gk, (1 / 0.7,)


def c_kernel(kernel, s, other, g, want_grad, settings):
    if kernel == "dense_divergence":
        alpha, cap, has_cap, inv_temp = settings
        return _c.dense(s, other, g if want_grad else None, alpha, cap if has_cap else None, inv_temp, want_grad)
    return _c.selected(s, other, g if want_grad else None, settings[0], want_grad)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_played_block_does_not_depend_on_the_order_of_its_threads(stand_in, dtype):
    """The phases, with the threads of each phase run forward, in reverse and shuffled: identical bits. A block of one
    thread is the C kernel bit for bit; a larger block is within the stated tolerance of it."""
    for kernel, s, other, g, settings in cases(dtype):
        for want_grad in (False, True):
            upstream = g if want_grad else None
            from_c = c_kernel(kernel, s, other, g, want_grad, settings)
            assert not bool(torch.isnan(from_c).any())
            for nt in (1, 2, 3, 8, 32, 256):
                forward = run_block(stand_in, "play", kernel, s, other, upstream, want_grad, *settings, nt, 0, 0)
                for order, seed in ((1, 0), (2, 1), (2, 2), (2, 3)):
                    again = run_block(
                        stand_in, "play", kernel, s, other, upstream, want_grad, *settings, nt, order, seed
                    )
                    assert torch.equal(forward, again), (kernel, s.shape, settings, want_grad, nt, order, seed)
                if nt == 1:
                    assert torch.equal(forward, from_c), (kernel, s.shape, settings, want_grad)
                assert close(forward, from_c, TOL[dtype]), (
                    kernel,
                    s.shape,
                    settings,
                    want_grad,
                    nt,
                    (forward - from_c).abs().max(),
                )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_cuda_kernel_text_on_real_threads(stand_in, dtype):
    """The kernel entries of nd_cuda.cu themselves, a block being host threads that run at once and wait for each
    other at every __syncthreads(): the same bits as the phases played one thread after another."""
    for kernel, s, other, g, settings in cases(dtype):
        for want_grad in (False, True):
            upstream = g if want_grad else None
            for nt in (1, 2, 5, 16):
                played = run_block(stand_in, "play", kernel, s, other, upstream, want_grad, *settings, nt, 0, 0)
                at_once = run_block(stand_in, "threads", kernel, s, other, upstream, want_grad, *settings, nt)
                assert torch.equal(played, at_once), (kernel, s.shape, settings, want_grad, nt)
            assert torch.equal(
                run_block(stand_in, "threads", kernel, s, other, upstream, want_grad, *settings, 1),
                c_kernel(kernel, s, other, g, want_grad, settings),
            )


def test_the_cuda_kernel_text_under_thread_sanitizer():
    """With the barriers in place ThreadSanitizer finds no race between the threads of a block; with the barriers
    taken away it finds some, which shows that it would."""
    if cxx() is None:
        pytest.skip("no C++ compiler")
    flags = ("-O1", "-g", "-std=c++17", "-pthread", "-ffp-contract=off", "-fsanitize=thread", "-DND_MAIN")
    try:
        with_barrier, without = _c.build(STAND_IN, flags, cxx()), _c.build(STAND_IN, (*flags, "-DND_NO_BARRIER"), cxx())
    except RuntimeError as error:
        pytest.skip(f"ThreadSanitizer is not available: {error}")
    sums = set()
    for nt in (1, 3, 16, 64):
        run = subprocess.run([str(with_barrier), str(nt)], capture_output=True, text=True, timeout=150)
        if "FATAL: ThreadSanitizer" in run.stderr:
            pytest.skip(f"ThreadSanitizer cannot start here: {run.stderr.strip().splitlines()[0]}")
        assert run.returncode == 0 and "ThreadSanitizer" not in run.stderr, run.stderr[-2000:]
        sums.add(run.stdout.split("checksum")[1].strip())
    assert len(sums) == 1  # to the six decimals printed
    racing = subprocess.run([str(without), "16"], capture_output=True, text=True, timeout=150)
    assert "ThreadSanitizer: data race" in racing.stderr


def test_the_python_side_of_the_cuda_build(stand_in, monkeypatch):
    """`_cuda.dense` and `_cuda.selected` with only the launch replaced: the stand-in receives what a GPU would. The
    arguments must be, in order and in type, what the kernels in nd_cuda.cu declare, and the results must be right."""
    launches = []

    def launch(name, like, rows, *arguments):
        launches.append((name, arguments))
        values = [argument if type(argument) is int else argument.item() for argument in arguments]
        getattr(stand_in, name.replace("nd_", "nd_threads_", 1))(
            *[value or None for value in values[:5]], rows, *values[5:], 4
        )

    monkeypatch.setattr(_cuda, "_launch", launch)
    monkeypatch.setattr(kernels, "_backend", lambda *tensors: _cuda)
    for dtype in (torch.float32, torch.float64):
        s, t = logits(5, 48, 43, dtype), logits(5, 48, 44, dtype)
        ids = torch.randint(0, 48, (5, 3), generator=torch.Generator().manual_seed(45))
        weights = torch.randn(5, 3, generator=torch.Generator().manual_seed(46), dtype=torch.float64)
        for alpha, cap in ((0.0, None), (0.5, clear_cap(s, t, 0.5, 0.7)), (1.0, None)):
            got, got_grad = value_and_gradient(
                lambda x: kernels.dense_divergence(x, t, alpha, cap, 0.7), s, weights[:, 0]
            )
            want, want_grad = value_and_gradient(lambda x: reference(x, t, alpha, cap, 0.7), s.double(), weights[:, 0])
            assert close(got, want, TOL[dtype]) and close(got_grad, want_grad, TOL[dtype])
        got, got_grad = value_and_gradient(lambda x: kernels.selected_logprob(x, ids, 0.7), s, weights)
        want, want_grad = value_and_gradient(
            lambda x: torch.log_softmax(x / 0.7, -1).gather(-1, ids), s.double(), weights
        )
        assert close(got, want, TOL[dtype]) and close(got_grad, want_grad, TOL[dtype])

    text = (SOURCES / "nd_cuda.cu").read_text()
    assert _cuda.BLOCK == int(re.search(r"#define ND_BLOCK (\d+)", text).group(1))
    assert {name for name, _ in launches} == set(_cuda.NAMES)
    # an address as a plain int, a scalar as a NumPy scalar with its C type: what cuda.core's documentation shows
    as_passed = {"pointer": int, "long long": np.int64, "double": np.float64, "int": np.int32}
    for name, arguments in launches:
        declared = re.search(rf"ND_\({name[:-4]}\)\((.*?)\) \{{", text).group(1).split(", ")
        kinds = ["pointer" if "*" in parameter else parameter.rsplit(" ", 1)[0] for parameter in declared]
        assert [type(argument) for argument in arguments] == [as_passed[kind] for kind in kinds], (name, kinds)


def test_the_text_given_to_nvrtc_is_valid_cuda(tmp_path):
    """clang's CUDA mode, without a CUDA toolkit, accepts the translation unit; and it refuses device code that calls
    host code and a phase that is not device code, which shows that it looks."""
    clang = shutil.which("clang++")
    command = [
        clang,
        "-x",
        "cuda",
        "--cuda-host-only",
        "-nocudainc",
        "-nocudalib",
        "-fsyntax-only",
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-include",
        str(STAND_IN.parent / "cuda_syntax.h"),
    ]

    def check(text):
        (tmp_path / "unit.cu").write_text(text)
        return subprocess.run([*command, str(tmp_path / "unit.cu")], capture_output=True, text=True)

    if clang is None or check("__global__ void nothing() { __syncthreads(); }\n").returncode != 0:
        pytest.skip("no clang++ with a CUDA mode")
    source = _cuda.source()
    assert "#include" not in source and all(name[:-4] in source for name in _cuda.NAMES)
    checked = check(source)
    assert checked.returncode == 0, checked.stderr[-2000:]
    calls_host = "float host_only(float);\n" + source.replace(
        "ND_EXP((c->s[j] - ms) * c->it)", "host_only((c->s[j] - ms) * c->it)", 1
    )
    not_device = source.replace("static __device__ __forceinline__", "static inline")
    assert calls_host != "float host_only(float);\n" + source and not_device != source
    assert check(calls_host).returncode != 0 and check(not_device).returncode != 0


# ---------------------------------------------------------------------------------------------------------------
# on an NVIDIA GPU only: run with `pytest -m cuda`
# ---------------------------------------------------------------------------------------------------------------


@pytest.fixture()
def gpu(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    pytest.importorskip("cuda.core")
    monkeypatch.setenv("NANODISTILLATION_KERNELS", "cuda")
    return torch.device("cuda")


@pytest.mark.cuda
def test_cuda_status(gpu, monkeypatch):
    status = kernels.status()
    assert status["cuda"] == "cuda" and "NVRTC" in status["cuda_reason"], status
    monkeypatch.setenv("NANODISTILLATION_KERNELS", "auto")
    assert kernels._backend(torch.zeros(1, 2, device=gpu)) is _cuda and kernels.status()["cuda"] == "cuda"


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_agrees_with_c(gpu, dtype, monkeypatch):
    needs_c()
    for kernel, s, other, g, settings in cases(dtype):
        for want_grad in (False, True):
            on_cpu = c_kernel(kernel, s, other, g, want_grad, settings)
            upstream = g.to(gpu) if want_grad else None
            if kernel == "dense_divergence":
                alpha, cap, has_cap, inv_temp = settings
                on_gpu = _cuda.dense(
                    s.to(gpu), other.to(gpu), upstream, alpha, cap if has_cap else None, inv_temp, want_grad
                )
            else:
                on_gpu = _cuda.selected(s.to(gpu), other.to(gpu), upstream, settings[0], want_grad)
            assert close(on_gpu, on_cpu, TOL[dtype]), (kernel, s.shape, settings, want_grad)


@pytest.mark.cuda
@pytest.mark.parametrize("n,v", [(300, 50000), (64, 152000), (1025, 257)])
def test_cuda_many_rows_and_large_vocabularies(gpu, n, v):
    s, t = logits(n, v, 50, device=gpu), logits(n, v, 51, device=gpu)
    weights = torch.randn(n, generator=torch.Generator().manual_seed(52), dtype=torch.float64).to(gpu)
    for alpha in (0.0, 0.5, 1.0):
        got, got_grad = value_and_gradient(lambda x: kernels.dense_divergence(x, t, alpha), s, weights)
        want, want_grad = value_and_gradient(lambda x: reference(x, t, alpha), s.double(), weights)
        assert close(got, want, TOL[torch.float32]) and close(got_grad, want_grad, TOL[torch.float32]), (n, v, alpha)
    ids = torch.topk(s, 16, dim=-1).indices
    assert close(
        kernels.selected_logprob(s, ids), torch.log_softmax(s.double(), -1).gather(-1, ids), TOL[torch.float32]
    )


@pytest.mark.cuda
def test_cuda_streams_and_devices(gpu):
    """The kernels run on the stream PyTorch has current, and leave PyTorch's current device as it was."""
    s, t = logits(9, 1000, 53, device=gpu), logits(9, 1000, 54, device=gpu)
    want = reference(s, t, 0.5)
    before = torch.cuda.current_device()
    with torch.cuda.stream(torch.cuda.Stream(device=gpu)):
        x = s.clone().requires_grad_(True)
        loss = kernels.dense_divergence(x, t, 0.5)
        loss.sum().backward()
        assert close(loss, want, TOL[torch.float32]) and bool(torch.isfinite(x.grad).all())
    assert torch.cuda.current_device() == before
    if torch.cuda.device_count() > 1:
        other = torch.device("cuda", torch.cuda.device_count() - 1)
        assert close(kernels.dense_divergence(s.to(other), t.to(other), 0.5), want, TOL[torch.float32])
        assert torch.cuda.current_device() == before
    for _ in range(20):  # freed and reused memory between queued launches
        assert close(kernels.dense_divergence(s + 0.0, t + 0.0, 1.0), reference(s, t, 1.0), TOL[torch.float32])
