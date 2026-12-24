"""The C build of the kernels: compiled at first use with the system compiler, loaded with ctypes.

The library is cached under a name that is a hash of the sources, the compiler and the flags, and is put in place with
an atomic rename, so threads or processes that build it at the same moment cannot see half a file. `ctypes.CDLL`
releases the interpreter lock for the length of a call, which is what lets a few Python threads share the rows.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

HERE = Path(__file__).parent
FLAGS = ("-O3", "-fPIC", "-shared", "-std=c99")  # never -ffast-math: the kernels rely on NaN and infinity
SUFFIX = {torch.float32: "f32", torch.float64: "f64"}
MIN_ELEMENTS_PER_THREAD = 1 << 19  # below this a second thread costs more than it saves

_lock = threading.Lock()
_library = None
_error: str | None = None


def compiler() -> str | None:
    for name in (os.environ.get("CC"), "cc", "gcc", "clang"):
        if name and shutil.which(name.split()[0]):
            return name
    return None


def cache_dir() -> Path:
    root = os.environ.get("NANODISTILLATION_CACHE")
    if not root:
        root = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "nanodistillation")
    return Path(root)


def build(source: Path, flags: tuple = FLAGS, cc: str | None = None) -> Path:
    """Compile `source` (which may include the kernel sources) with the C compiler, or with `cc`, and return the path
    of the result; from the cache when the same sources were compiled with the same compiler and flags before."""
    cc = cc or compiler()
    if cc is None:
        raise RuntimeError("no C compiler found (looked for $CC, cc, gcc and clang)")
    digest = hashlib.sha256()
    for part in (cc, " ".join(flags), platform.platform(), source.read_bytes(), (HERE / "nd_kernels.h").read_bytes(), (HERE / "nd_cuda.cu").read_bytes()):
        digest.update(part if isinstance(part, bytes) else part.encode())
        digest.update(b"\0")
    name = f"{source.stem}-{digest.hexdigest()[:16]}.so"
    for folder in (cache_dir(), Path(tempfile.gettempdir()) / f"nanodistillation-{os.getuid() if hasattr(os, 'getuid') else 0}"):
        target = folder / name
        if target.exists():
            return target
        try:
            folder.mkdir(parents=True, exist_ok=True)
            handle, temporary = tempfile.mkstemp(dir=folder, suffix=".tmp")
            os.close(handle)
        except OSError:
            continue  # a cache folder that cannot be written: try the next one
        try:
            done = subprocess.run([*cc.split(), *flags, f"-I{HERE}", str(source), "-o", temporary, "-lm"], capture_output=True, text=True)
            if done.returncode != 0:
                raise RuntimeError(f"{cc} could not compile {source.name}: {done.stderr.strip()[-800:]}")
            os.chmod(temporary, 0o755)
            os.replace(temporary, target)  # atomic: whoever builds at the same moment sees no file or a whole one
            return target
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    raise RuntimeError(f"no folder to keep the compiled kernels in (tried {cache_dir()} and the temporary folder)")


def library():
    """The loaded library, or None when it could not be built; `error()` then says why."""
    global _library, _error
    if _library is None and _error is None:
        with _lock:
            if _library is None and _error is None:
                try:
                    lib = ctypes.CDLL(str(build(HERE / "nd_cpu.c")))
                    pointer, size, real = ctypes.c_void_p, ctypes.c_int64, ctypes.c_double
                    for suffix in SUFFIX.values():
                        dense = getattr(lib, f"nd_dense_divergence_{suffix}")
                        dense.argtypes, dense.restype = [pointer] * 5 + [size, size, real, real, ctypes.c_int, real], None
                        selected = getattr(lib, f"nd_selected_logprob_{suffix}")
                        selected.argtypes, selected.restype = [pointer] * 5 + [size, size, size, real], None
                    _library = lib
                except Exception as error:  # no compiler, a failed compile, a library that does not load
                    _error = str(error)
    return _library


def error() -> str | None:
    return _error


def _over_rows(call, rows: int, elements: int) -> None:
    """Run `call(first_row, last_row)` over all rows, split over at most `torch.get_num_threads()` threads."""
    threads = max(1, min(torch.get_num_threads(), rows, elements // MIN_ELEMENTS_PER_THREAD))
    if threads == 1:
        return call(0, rows)
    bounds = [rows * i // threads for i in range(threads + 1)]
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(call, bounds[:-1], bounds[1:]))


def _at(tensor, row: int, width: int):
    """Address of a row of a contiguous tensor, or a null pointer."""
    return None if tensor is None else tensor.data_ptr() + row * width * tensor.element_size()


def dense(s, t, g, alpha: float, cap: float | None, inv_temp: float, want_grad: bool):
    """Loss `[N]`, or with `want_grad` the gradient `[N, V]` for upstream gradients `g [N]`. Contiguous CPU tensors."""
    n, v = s.shape
    out = torch.empty((n, v) if want_grad else (n,), dtype=s.dtype)
    function = getattr(library(), f"nd_dense_divergence_{SUFFIX[s.dtype]}")

    def call(first, last):
        loss, grad = (None, _at(out, first, v)) if want_grad else (_at(out, first, 1), None)
        function(_at(s, first, v), _at(t, first, v), _at(g, first, 1), loss, grad, last - first, v, alpha, cap or 0.0, cap is not None, inv_temp)

    _over_rows(call, n, n * v)
    return out


def selected(s, ids, g, inv_temp: float, want_grad: bool):
    """Log-probabilities `[N, K]`, or with `want_grad` the gradient `[N, V]` for upstream gradients `g [N, K]`."""
    (n, v), k = s.shape, ids.shape[1]
    out = torch.empty((n, v) if want_grad else (n, k), dtype=s.dtype)
    function = getattr(library(), f"nd_selected_logprob_{SUFFIX[s.dtype]}")

    def call(first, last):
        logp, grad = (None, _at(out, first, v)) if want_grad else (_at(out, first, k), None)
        function(_at(s, first, v), _at(ids, first, k), _at(g, first, k), logp, grad, last - first, v, k, inv_temp)

    _over_rows(call, n, n * v)
    return out
