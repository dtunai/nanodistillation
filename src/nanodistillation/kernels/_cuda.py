"""The CUDA build of the kernels: compiled at first use with NVRTC through NVIDIA's `cuda.core`, launched on the
tensor's device and on PyTorch's current stream for that device.

`cuda.core` (the package `cuda-core`) is an optional dependency. It was chosen over CuPy's `RawModule` because it does
only what is needed here: it compiles a string with NVRTC and launches the result on addresses, so a tensor is passed
as `tensor.data_ptr()` with nothing wrapped and nothing copied, and no second array library with its own memory pool
comes into the process. PyTorch's Linux wheels already depend on the NVRTC library it calls.

Every call below follows the cuda.core documentation and source as read on 24 December 2026:
`Device(i).set_current()` makes the device's primary context current, which is the context PyTorch uses;
`Device.create_stream(obj)` wraps an object with the `__cuda_stream__` protocol; `Program(code, "c++", options)
.compile("cubin").get_kernel(name)`; `launch(stream, LaunchConfig(grid=..., block=...), kernel, *args)`. Kernel
arguments are passed the way the documentation shows for PyTorch tensors: an address as a plain Python int
(`tensor.data_ptr()`), and every scalar as a NumPy scalar, which carries its C type. A launch only queues the kernel.
PyTorch queues what it does next with these tensors on the same stream, so nothing has to wait here.

Status: experimental. `python -m pytest -m cuda` runs its tests on a GPU.
"""

from __future__ import annotations

import io
import threading
from pathlib import Path

import torch

HERE = Path(__file__).parent
BLOCK = 256  # threads in a block; ND_BLOCK in nd_cuda.cu
SUFFIX = {torch.float32: "f32", torch.float64: "f64"}
NAMES = tuple(
    f"{kernel}_{suffix}" for kernel in ("nd_dense_divergence", "nd_selected_logprob") for suffix in SUFFIX.values()
)

_lock = threading.Lock()
_kernels: dict[int, dict] = {}
_errors: dict[int, str] = {}


def source() -> str:
    """The translation unit given to NVRTC: nd_cuda.cu with the text of nd_kernels.h in place of each include."""
    return (HERE / "nd_cuda.cu").read_text().replace('#include "nd_kernels.h"', (HERE / "nd_kernels.h").read_text())


class _TorchStream:
    """For a PyTorch whose streams do not have the `__cuda_stream__` protocol themselves."""

    def __init__(self, stream):
        self.stream = stream

    def __cuda_stream__(self):
        return (0, self.stream.cuda_stream)


def kernels(index: int):
    """The compiled kernels for a device, or None when they could not be built; `error(index)` then says why."""
    if index not in _kernels and index not in _errors:
        with _lock:
            if index not in _kernels and index not in _errors:
                log = io.StringIO()
                try:
                    from cuda.core import Device, Program, ProgramOptions

                    with torch.cuda.device(index):  # PyTorch puts its own current device back afterwards
                        device = Device(index)
                        device.set_current()
                        module = Program(
                            source(), code_type="c++", options=ProgramOptions(std="c++17", arch=f"sm_{device.arch}")
                        ).compile("cubin", logs=log)
                        _kernels[index] = {name: module.get_kernel(name) for name in NAMES}
                except Exception as error:  # cuda.core missing, no NVRTC, a compile error
                    _errors[index] = f"{type(error).__name__}: {error} {log.getvalue()[-800:]}".strip()
    return _kernels.get(index)


def error(index: int | None = None) -> str | None:
    if index is not None:
        return _errors.get(index)
    return next(iter(_errors.values()), None)


def _launch(name: str, like: torch.Tensor, rows: int, *arguments) -> None:
    from cuda.core import Device, LaunchConfig, launch

    if rows == 0:
        return
    index = like.device.index if like.device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(index):  # PyTorch puts its own current device back afterwards
        device = Device(index)
        device.set_current()
        current = torch.cuda.current_stream(index)
        stream = device.create_stream(current if hasattr(current, "__cuda_stream__") else _TorchStream(current))
        launch(stream, LaunchConfig(grid=rows, block=BLOCK), kernels(index)[name], *arguments)


def _address(tensor) -> int:
    return 0 if tensor is None else tensor.data_ptr()


def dense(s, t, g, alpha: float, cap: float | None, inv_temp: float, want_grad: bool, both: bool = False):
    """Loss `[N]`, or with `want_grad` the gradient `[N, V]` for upstream gradients `g [N]`; with `both`, the loss and
    the gradient for upstream gradients of 1, from one launch. Contiguous CUDA tensors."""
    import numpy as np  # cuda-core depends on it; scalars need an explicit C type

    n, v = s.shape
    loss = None if want_grad and not both else torch.empty((n,), dtype=s.dtype, device=s.device)
    grad = torch.empty((n, v), dtype=s.dtype, device=s.device) if want_grad or both else None
    _launch(
        f"nd_dense_divergence_{SUFFIX[s.dtype]}",
        s,
        n,
        s.data_ptr(),
        t.data_ptr(),
        0 if both else _address(g),
        _address(loss),
        _address(grad),
        np.int64(v),
        np.float64(alpha),
        np.float64(cap or 0.0),
        np.int32(cap is not None),
        np.float64(inv_temp),
    )
    return (loss, grad) if both else (grad if want_grad else loss)


def selected(s, ids, g, inv_temp: float, want_grad: bool):
    """Log-probabilities `[N, K]`, or with `want_grad` the gradient `[N, V]` for upstream gradients `g [N, K]`."""
    import numpy as np

    (n, v), k = s.shape, ids.shape[1]
    out = torch.empty((n, v) if want_grad else (n, k), dtype=s.dtype, device=s.device)
    logp, grad = (0, out.data_ptr()) if want_grad else (out.data_ptr(), 0)
    _launch(
        f"nd_selected_logprob_{SUFFIX[s.dtype]}",
        s,
        n,
        s.data_ptr(),
        ids.data_ptr(),
        _address(g),
        logp,
        grad,
        np.int64(v),
        np.int64(k),
        np.float64(inv_temp),
    )
    return out
