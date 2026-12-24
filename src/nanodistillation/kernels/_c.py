"""The C build of the kernels: compiled at first use with the system compiler, loaded with ctypes.

The library is cached under a name that is a hash of the sources, the compiler and the flags, and is put in place with
an atomic rename, so threads or processes that build it at the same moment cannot see half a file. A library is code
that will run, so the cache folder must belong to this user alone; otherwise a private folder of this process is used. `ctypes.CDLL`
releases the interpreter lock for the length of a call, which is what lets a few Python threads share the rows.
"""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import os
import platform
import shutil
import stat
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

HERE = Path(__file__).parent
# Never -ffast-math: the kernels rely on NaN and infinity. And no contraction of a multiply and an add into one fused
# operation: compilers differ in whether they do it by default (gcc does not in ISO C, clang does), and with it the
# same source would give different last bits from one compiler to the next.
FLAGS = ("-O3", "-fPIC", "-shared", "-std=c99", "-ffp-contract=off")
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
        root = os.path.join(
            os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "nanodistillation"
        )
    return Path(root)


def build(source: Path, flags: tuple = FLAGS, cc: str | None = None) -> Path:
    """Compile `source` (which may include the kernel sources) with the C compiler, or with `cc`, and return the path
    of the result; from the cache when the same sources were compiled with the same compiler and flags before."""
    cc = cc or compiler()
    if cc is None:
        raise RuntimeError("no C compiler found (looked for $CC, cc, gcc and clang)")
    digest = hashlib.sha256()
    for part in (
        cc,
        " ".join(flags),
        platform.platform(),
        source.read_bytes(),
        (HERE / "nd_kernels.h").read_bytes(),
        (HERE / "nd_cuda.cu").read_bytes(),
    ):
        digest.update(part if isinstance(part, bytes) else part.encode())
        digest.update(b"\0")
    name = f"{source.stem}-{digest.hexdigest()[:16]}.so"
    for folder in (cache_dir(), None):
        try:
            if folder is None:  # the cache cannot be used: a folder of this process alone, readable by nobody else
                folder = _private_folder()
            else:
                folder.mkdir(parents=True, exist_ok=True)
                if not _only_ours(folder):
                    continue  # a library is code that will run: never load one from a folder others can write to
            target = folder / name
            if target.exists():
                return target
            handle, temporary = tempfile.mkstemp(dir=folder, suffix=".tmp")
            os.close(handle)
        except OSError:
            continue  # a folder that cannot be written: try the next one
        try:
            done = subprocess.run(
                [*cc.split(), *flags, f"-I{HERE}", str(source), "-o", temporary, "-lm"], capture_output=True, text=True
            )
            if done.returncode != 0:
                raise RuntimeError(f"{cc} could not compile {source.name}: {done.stderr.strip()[-800:]}")
            os.chmod(temporary, 0o755)
            os.replace(temporary, target)  # atomic: whoever builds at the same moment sees no file or a whole one
            return target
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    raise RuntimeError(f"no folder to keep the compiled kernels in (tried {cache_dir()} and a temporary folder)")


_private: Path | None = None


def _private_folder() -> Path:
    """A folder made for this process with access for its owner only, removed when the process ends."""
    global _private
    if _private is None:
        _private = Path(tempfile.mkdtemp(prefix="nanodistillation-"))
        atexit.register(shutil.rmtree, _private, ignore_errors=True)
    return _private


def _only_ours(folder: Path) -> bool:
    """Whether a folder belongs to this user and nobody else may write to it. Always true where the system has no
    such notion (Windows)."""
    if not hasattr(os, "getuid"):
        return True
    state = folder.stat()
    return state.st_uid == os.getuid() and not state.st_mode & (stat.S_IWGRP | stat.S_IWOTH)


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
                        dense.argtypes, dense.restype = (
                            [pointer] * 5 + [size, size, real, real, ctypes.c_int, real],
                            None,
                        )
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


def dense(s, t, g, alpha: float, cap: float | None, inv_temp: float, want_grad: bool, both: bool = False):
    """Loss `[N]`, or with `want_grad` the gradient `[N, V]` for upstream gradients `g [N]`; with `both`, the loss and
    the gradient for upstream gradients of 1, from one pass over the rows. Contiguous CPU tensors."""
    n, v = s.shape
    loss = None if want_grad and not both else torch.empty((n,), dtype=s.dtype)
    grad = torch.empty((n, v), dtype=s.dtype) if want_grad or both else None
    function = getattr(library(), f"nd_dense_divergence_{SUFFIX[s.dtype]}")

    def call(first, last):
        function(
            _at(s, first, v),
            _at(t, first, v),
            None if both else _at(g, first, 1),
            _at(loss, first, 1),
            _at(grad, first, v),
            last - first,
            v,
            alpha,
            cap or 0.0,
            cap is not None,
            inv_temp,
        )

    _over_rows(call, n, n * v)
    return (loss, grad) if both else (grad if want_grad else loss)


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
