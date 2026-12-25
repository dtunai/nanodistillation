"""Fused kernels for the loss over the vocabulary, in C for CPU tensors and in CUDA for CUDA tensors.

Two functions, each with an analytic gradient with respect to the student's logits:

- `dense_divergence(student_logits, teacher_logits, alpha, pointwise_clip, temperature)` is
  `objectives.divergence(log_softmax(s / T), log_softmax(t / T), alpha, pointwise_clip)`;
- `selected_logprob(logits, token_ids, temperature)` is `log_softmax(logits / T).gather(-1, token_ids)`.

Neither makes a tensor of the size of the logits beyond the gradient itself. `dense_divergence` makes the gradient
in its forward pass when one will be asked for, so the rows are read once for both. The
PyTorch code they stand for is still here, as `reference_dense_divergence` and `reference_selected_logprob`: it is the
fallback, and it is what the tests compare the kernels with.

The environment variable `NANODISTILLATION_KERNELS` chooses: `auto` (the default) uses the C kernels for CPU tensors
and the CUDA kernels for CUDA tensors, and PyTorch wherever a kernel cannot be built, with one warning; `off` uses
PyTorch everywhere; `c` and `cuda` use only that build, and raise an error when it cannot be had. `status()` says
which is in use and why. float32 and float64 run in the kernels; other types are cast to float32 first.
"""

from __future__ import annotations

import os
import warnings

import torch
from torch.autograd.function import once_differentiable

from . import _c, _cuda

__all__ = ["dense_divergence", "reference_dense_divergence", "reference_selected_logprob", "selected_logprob", "status"]

_MODES = ("auto", "off", "c", "cuda")
_warned: set[str] = set()


def _mode() -> str:
    mode = os.environ.get("NANODISTILLATION_KERNELS", "auto").strip().lower() or "auto"
    if mode not in _MODES:
        raise ValueError(f"NANODISTILLATION_KERNELS is {mode!r}; it must be one of {', '.join(_MODES)}")
    return mode


def _probe(kind: str, index: int | None = None) -> tuple[bool, str]:
    """Whether a build can be used, and why or why not."""
    if kind == "c":
        return (True, "compiled with the system compiler") if _c.library() is not None else (False, _c.error())
    if not torch.cuda.is_available():
        return False, "PyTorch sees no CUDA device"
    device_index = torch.cuda.current_device() if index is None else index
    return (
        (True, "compiled with NVRTC through cuda.core")
        if _cuda.kernels(device_index) is not None
        else (False, _cuda.error(device_index))
    )


def _backend(*tensors):
    """The module that will run these tensors, or None for PyTorch."""
    mode, device = _mode(), tensors[0].device
    kind = {"cpu": "c", "cuda": "cuda"}.get(device.type)  # Apple MPS and every other device use PyTorch
    if mode == "off" or kind is None or mode not in ("auto", kind) or any(t.device != device for t in tensors):
        return None
    usable, why = _probe(kind, device.index or 0)
    if usable:
        return _c if kind == "c" else _cuda
    if mode == kind:
        raise RuntimeError(f"NANODISTILLATION_KERNELS={mode} but the {kind} kernels cannot be used: {why}")
    if kind not in _warned:
        _warned.add(kind)
        warnings.warn(
            f"nanodistillation: the {kind} kernels cannot be used ({why}); using PyTorch instead",
            RuntimeWarning,
            stacklevel=3,
        )
    return None


def status() -> dict:
    """Which backend runs CPU tensors and which runs CUDA tensors, and why. Builds the kernels if that is still to do."""
    mode, report = _mode(), {}
    for device, kind in (("cpu", "c"), ("cuda", "cuda")):
        if mode not in ("auto", kind):
            report[device], report[f"{device}_reason"] = "torch", f"NANODISTILLATION_KERNELS={mode}"
        else:
            usable, why = _probe(kind)
            report[device], report[f"{device}_reason"] = (kind if usable else "torch"), why
    return {"mode": mode, **report, "threads": torch.get_num_threads(), "cache": str(_c.cache_dir())}


def reference_dense_divergence(
    student_logits, teacher_logits, alpha: float, pointwise_clip: float | None = None, temperature: float = 1.0
) -> torch.Tensor:
    from ..objectives import divergence  # here, because objectives imports this package

    student, teacher = student_logits.float(), teacher_logits.float()
    if temperature != 1.0:
        student, teacher = student / temperature, teacher / temperature
    return divergence(torch.log_softmax(student, -1), torch.log_softmax(teacher, -1), alpha, pointwise_clip)


def reference_selected_logprob(logits, token_ids, temperature: float = 1.0) -> torch.Tensor:
    logits = logits.float()
    if temperature != 1.0:
        logits = logits / temperature
    return torch.log_softmax(logits, -1).gather(-1, token_ids)


def _rows(tensor: torch.Tensor) -> torch.Tensor:
    """`[..., V]` as contiguous rows `[N, V]` of a type the kernels read."""
    if tensor.dtype not in (torch.float32, torch.float64):
        tensor = tensor.float()
    return tensor.reshape(-1, tensor.shape[-1]).contiguous()


class _DenseDivergence(torch.autograd.Function):
    """With `eager` the forward pass also makes the gradient for upstream gradients of 1, in the same pass over the
    rows, and the backward pass only scales it. Otherwise, and for a second backward pass, the kernel runs again."""

    @staticmethod
    def forward(ctx, student, teacher, backend, alpha, cap, inv_temp, eager):
        ctx.save_for_backward(student, teacher)
        ctx.settings = (backend, alpha, cap, inv_temp)
        ctx.ready = None
        if not eager:
            return backend.dense(student, teacher, None, alpha, cap, inv_temp, False)
        loss, ctx.ready = backend.dense(student, teacher, None, alpha, cap, inv_temp, False, both=True)
        return loss

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        (student, teacher), (backend, alpha, cap, inv_temp) = ctx.saved_tensors, ctx.settings
        ready, ctx.ready = ctx.ready, None
        if ready is not None:
            ready.mul_(upstream.unsqueeze(-1))
            ready[upstream == 0] = 0  # exactly zero for a row whose loss was multiplied by zero, whatever its logits
            return ready, None, None, None, None, None, None
        return (
            backend.dense(student, teacher, upstream.contiguous(), alpha, cap, inv_temp, True),
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _SelectedLogprob(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, ids, backend, inv_temp):
        ctx.save_for_backward(logits, ids)
        ctx.settings = (backend, inv_temp)
        return backend.selected(logits, ids, None, inv_temp, False)

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        (logits, ids), (backend, inv_temp) = ctx.saved_tensors, ctx.settings
        return backend.selected(logits, ids, upstream.contiguous(), inv_temp, True), None, None, None


def dense_divergence(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    alpha: float,
    pointwise_clip: float | None = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Divergence between `softmax(student / T)` and `softmax(teacher / T)` over the last axis: forward KL at alpha 0,
    reverse KL at alpha 1, the generalized Jensen-Shannon mixture in between, with an optional cap on each
    vocabulary entry's term. Gradients flow to the student's logits only; a teacher that needs gradients, and second
    derivatives, go through PyTorch (`reference_dense_divergence`)."""
    if student_logits.shape != teacher_logits.shape or student_logits.shape[-1] == 0:
        raise ValueError(
            f"student and teacher logits need the same shape and a vocabulary, got {tuple(student_logits.shape)} and {tuple(teacher_logits.shape)}"
        )
    backend = (
        None if teacher_logits.requires_grad and torch.is_grad_enabled() else _backend(student_logits, teacher_logits)
    )
    if backend is None:
        return reference_dense_divergence(student_logits, teacher_logits, alpha, pointwise_clip, temperature)
    student = _rows(student_logits)
    teacher = _rows(teacher_logits.detach()).to(student.dtype)
    cap = None if pointwise_clip is None else float(pointwise_clip)
    eager = torch.is_grad_enabled() and student.requires_grad  # a gradient will be asked for: make it in the same pass
    loss = _DenseDivergence.apply(student, teacher, backend, float(alpha), cap, 1.0 / float(temperature), eager)
    return loss.reshape(student_logits.shape[:-1])


def selected_logprob(logits: torch.Tensor, token_ids: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """`log_softmax(logits / T)` at `token_ids`: logits `[..., V]`, ids `[..., K]`, result `[..., K]`. Every id must be
    in the vocabulary (clamp padding first), as for `gather`."""
    if logits.shape[:-1] != token_ids.shape[:-1] or logits.shape[-1] == 0:
        raise ValueError(
            f"logits [..., V] and token ids [..., K] need the same leading shape, got {tuple(logits.shape)} and {tuple(token_ids.shape)}"
        )
    backend = _backend(logits, token_ids)
    if backend is None:
        return reference_selected_logprob(logits, token_ids, temperature)
    rows = _rows(logits)
    ids = token_ids.reshape(-1, token_ids.shape[-1]).long().contiguous()
    if backend is _c and ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= rows.shape[1]):
        raise IndexError(f"token ids must be in [0, {rows.shape[1]}), got {int(ids.min())} to {int(ids.max())}")
    return _SelectedLogprob.apply(rows, ids, backend, 1.0 / float(temperature)).reshape(token_ids.shape)
