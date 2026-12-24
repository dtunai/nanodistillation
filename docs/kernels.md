# Kernels

The loss over the vocabulary is the one place where this library runs code of its own in C and CUDA. Sampling and
serving belong to vLLM and SGLang and the forward pass to PyTorch; a kernel there would only repeat them. The loss is
different: it is a narrow piece of arithmetic with a gradient in closed form, and the PyTorch path builds several
tensors of the size of the logits to compute it (two `log_softmax`, the elementwise divergence, and for the mixture a
stacked pair and two more). A kernel keeps a handful of numbers per row and writes the gradient where it belongs.

| Kernel | Equal to | Used by |
|---|---|---|
| `kernels.dense_divergence(student_logits, teacher_logits, alpha, pointwise_clip, temperature)` | `divergence(log_softmax(s / T), log_softmax(t / T), alpha, pointwise_clip)` | the `full_logits` mode: `gkd`, `opsd`, `sdft_paper` |
| `kernels.selected_logprob(logits, token_ids, temperature)` | `log_softmax(logits / T).gather(-1, token_ids)` | the realized-token loss, both top-k modes, a local teacher's scores, the step's metrics |

They are on by default. `NANODISTILLATION_KERNELS` chooses: `auto` (the default) runs CPU tensors in C and CUDA
tensors in CUDA, and PyTorch wherever a kernel cannot be built, with one warning; `off` runs PyTorch everywhere; `c`
and `cuda` run only that build and raise an error when it cannot be had.

```python
import nanodistillation.kernels as kernels

kernels.status()
# {'mode': 'auto', 'cpu': 'c', 'cpu_reason': 'compiled with the system compiler',
#  'cuda': 'torch', 'cuda_reason': 'PyTorch sees no CUDA device', 'threads': 2, 'cache': '~/.cache/nanodistillation'}
```

How they are built:

- **One source.** `kernels/nd_kernels.h` holds each kernel once, as phases over one row: the maxima, the sums of
  exponentials, the loss with the sum of its adjoints, the gradient. In a phase a thread writes only its own slots and
  its own strided entries and reads only what earlier phases wrote. `nd_cpu.c` runs the phases with one thread per
  row; `nd_cuda.cu` runs one block of 256 threads per row with `__syncthreads()` between phases. float32 and float64
  are the same text compiled twice. Sums are kept in double precision in both.
- **The gradient is analytic**, with respect to the student's logits only: `dL/ds_j = (a_j - p_j * sum_v a_v) / T`,
  where `a_v = dL/d log p_v` is `-q_v` for forward KL, `p_v * (log p_v - log q_v + 1)` for reverse KL and
  `(1 - alpha) * p_v * (log p_v - log m_v)` for the mixture, and zero for a term that was capped. A teacher that needs
  gradients, and second derivatives, go through PyTorch.
- **C** is compiled at first use with the system compiler (`$CC`, `cc`, `gcc` or `clang`) into
  `~/.cache/nanodistillation` (or `$NANODISTILLATION_CACHE`), under a name that hashes the source, the flags and the
  compiler, and loaded with `ctypes`. A library is code that will run, so it is never taken from a folder that
  others can write to; a private folder of the process is used instead. Rows are split over at most
  `torch.get_num_threads()` threads.
- **CUDA** (experimental) is compiled at first use by NVRTC through NVIDIA's `cuda-core` package, an optional dependency:
  `pip install "nanodistillation[cuda12]"` or `"nanodistillation[cuda13]"` (which install `cuda-core[cu12]` or
  `cuda-core[cu13]`), to match the CUDA of the PyTorch build. A tensor is passed
  by its address, nothing is copied, and the launch goes on PyTorch's device and current stream.
- **The PyTorch code stays**, as `kernels.reference_dense_divergence` and `kernels.reference_selected_logprob`: it is
  the fallback and what the tests compare with. Apple MPS tensors use it.

Where a kernel and the PyTorch path differ:

- float32 and float64 logits are read as they are; every other type (bfloat16, float16) is cast to float32 first. The
  PyTorch path casts everything to float32, float64 included.
- The float32 kernel keeps its sums in double precision, so it is closer to a float64 computation than the float32
  PyTorch path.
- Where a logit is minus infinity, a token with no probability, both give the same loss and the same finite
  gradient: that token's part of the sum is 0, and in the mixture the other distribution's part still counts.
- The top-k modes take the top-k on the logits, not on the log-probabilities. The order is the same; two logits that
  differ by less than the rounding of `log_softmax` can be picked differently.
- A token id outside the vocabulary is an `IndexError` in C. The CUDA build does not check: it returns the lowest
  float there.

A kernel builds no tensor of the size of the logits beyond the gradient itself, so the peak memory of the loss is
the gradient. When a gradient will be asked for, it is made in the same pass as the loss, and the backward pass only
scales what was kept. `examples/bench_kernels.py` prints the time and peak memory of both paths on the machine it
runs on.
