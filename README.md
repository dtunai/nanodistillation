<p align="center">
  <img src="https://raw.githubusercontent.com/dtunai/nanodistillation/main/assets/banner.svg" alt="nanodistillation: on-policy distillation and self-distillation for language models" width="100%">
</p>

<p align="center">
  <a href="https://github.com/dtunai/nanodistillation/actions/workflows/ci.yml"><img src="https://github.com/dtunai/nanodistillation/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/dtunai/nanodistillation/releases"><img src="https://img.shields.io/github/v/release/dtunai/nanodistillation?include_prereleases&label=release" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-Apache--2.0-blue" alt="Licence: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue" alt="Python 3.11, 3.12, 3.13">
</p>

A training framework for on-policy distillation and self-distillation of language models. One step, many methods,
with Hugging Face TRL, vLLM and SGLang.

The aim is a complete framework for this family: every published method as a recipe, every way of running a teacher,
and the tooling around them. This is an early version; "What a full library would contain" says where it stands.

**State, 24 December 2026:** an early version, not yet released. 58 tests pass on a CPU with tiny random models.
It has not been run against a real vLLM or SGLang server, and no model has been trained with it to any result. Read
"What is checked and what is not" before relying on it.

## Install

```
pip install "nanodistillation[trl] @ git+https://github.com/dtunai/nanodistillation"
```

That installs the current `main` with TRL beside it; leave out `[trl]` for the core alone (PyTorch and Transformers).
A released version is installed from its tag, `...nanodistillation@v0.1.0`, or from the wheel attached to the
[release](https://github.com/dtunai/nanodistillation/releases). Python 3.11 or newer.

## The idea

Every method of this family does the same three things:

1. the **student samples** completions for a batch of prompts,
2. a **teacher scores** those samples, token by token,
3. an **objective compares** the two distributions at each token, and the student takes a gradient step.

The methods differ in four choices, and a method here is a recipe that names them:

| Choice | Options |
|---|---|
| Who the teacher is | another model (`external`), one of several chosen per row (`routed`), the student itself (`self`) |
| What the teacher is shown | the same prompt, the prompt plus privileged context, a reprompt with a successful attempt and feedback |
| Which weights a self-teacher uses | the student's starting weights (`base`), its current weights (`live`), a moving average (`ema`) |
| The objective | reverse KL on the realized token, a divergence on the teacher's top-k, on the student's top-k, or on the whole vocabulary; forward KL, reverse KL or the mixture between them; optional position weights and importance clipping |

Where the teacher runs is a fifth, separate choice: in this process, behind vLLM, or behind SGLang.

## Methods

```python
import nanodistillation as nd
nd.available()   # ['gkd', 'iw_opd', 'mopd', 'opd', 'opd_student_topk', 'opd_topk', 'opsd', 'sdft', 'sdft_paper', 'sdpo', 'sdpo_paper']
```

| Recipe | Teacher | Shown to the teacher | Objective | Source | Same method in TRL 1.20 |
|---|---|---|---|---|---|
| `opd` | another model | the same prompt | reverse KL on the realized token | Thinking Machines Lab, "On-Policy Distillation", 2025 | nearest: `ServerDistillationTrainer` |
| `gkd` | another model, in this process | the same prompt | generalized JSD over the vocabulary | arXiv 2306.13649 | `DistillationTrainer` |
| `opd_topk` | another model, usually served | the same prompt | divergence on the teacher's top-k, with a tail bucket | a served teacher returns only its top-k | `AsyncDistillationTrainer` |
| `opd_student_topk` | another model, in this process or behind SGLang | the same prompt | reverse KL on the student's top 16, both sides renormalized on them | arXiv 2604.13016, equation 5 | none |
| `iw_opd` | another model | the same prompt | realized-token reverse KL, weighted by position | arXiv 2606.22600 | `IWOPDTrainer` |
| `mopd` | one of several, by `teacher_id`, with an optional `default` | the same prompt | reverse KL on the realized token, advantage clipped at 5 | arXiv 2606.30406 (its third stage) | `DistillationTrainer` with a dict of teachers |
| `sdft` | the student at its starting weights | prompt plus `privileged_context` | mixture divergence on the student's top 100, importance-clipped | TRL's settings for arXiv 2601.19897 | `SDFTTrainer`, its defaults |
| `sdft_paper` | a moving average of the student | prompt plus `privileged_context` | forward KL over the vocabulary | arXiv 2601.19897 as its authors ran it | `SDFTTrainer` with other settings |
| `opsd` | the student at its starting weights | prompt plus `privileged_context` | forward KL over the vocabulary, each term capped | arXiv 2601.18734 | none |
| `sdpo` | a moving average of the student | a successful attempt, and feedback | reverse KL on the realized token, importance-clipped | TRL's settings for arXiv 2601.20802 | `SDPOTrainer`, its defaults |
| `sdpo_paper` | a moving average of the student | a successful attempt, and feedback | Jensen-Shannon on the student's top 100, with a tail | arXiv 2601.20802 as it describes its loss | `SDPOTrainer` with other settings |

The two `_paper` recipes exist because the papers and TRL's defaults differ. The SDFT paper uses a moving-average
teacher and, by its repository's note, forward KL for every reported result; TRL defaults to the starting weights and a
mixture on the top 100. The SDPO paper adopts a Jensen-Shannon form; TRL defaults to the realized token. These points
were checked on the papers' own pages on 24 December 2026.

`nanodistillation.trl.trl_equivalent(nd.get("sdft"))` returns the TRL trainer, its config class and the settings that match a
recipe, or None for `opsd` and `opd_student_topk`. The defaults of `sdft`, `sdpo`, `iw_opd`, `opd_topk` and `opd` are TRL's defaults, and a
test checks that against the installed TRL.

## Use

One step, by hand:

```python
import nanodistillation as nd
from nanodistillation.backends import LocalModel, VLLMServer, SGLangServer

teacher = SGLangServer("http://localhost:30000")          # or VLLMServer("http://localhost:8001"), or LocalModel(model, pad_id, eos_id)
rows = [{"prompt": [{"role": "user", "content": "What is 17 * 23?"}]}]

loss, metrics = nd.distill_step(student, tokenizer, rows, nd.get("opd"), teacher=teacher, max_completion_length=256)
loss.backward()
```

With a `transformers.Trainer`:

```python
from nanodistillation import NanoDistillationTrainer

trainer = NanoDistillationTrainer(student, training_args, dataset, tokenizer, "sdft")   # the student teaches itself; dataset has prompt and privileged_context
trainer.train()
```

The dataset columns are TRL's: `prompt` (text or chat messages), `privileged_context` for self-teaching methods,
`teacher_id` for routed teachers. A row whose `teacher_id` is missing or names no teacher goes to the teacher
registered as `"default"`, when there is one.

A chat model with a thinking switch, more than one end token, and a teacher on a server:

```python
from nanodistillation.backends import check_tokenizer

check_tokenizer(teacher, tokenizer)                       # the server's /tokenize against the student's tokenizer; ValueError if they differ
loss, metrics = nd.distill_step(
    student, tokenizer, rows, nd.get("opd"), teacher=teacher,
    chat_template_kwargs={"reasoning_effort": "low"},     # arguments of the chat template, for the student's prompt
    teacher_chat_template_kwargs=None,                    # None: the teacher's prompt gets the same; a dict: its own
    stop_token_ids=None,                                  # None: the tokenizer's end token and those of student.generation_config
)
```

`NanoDistillationTrainer` takes the same three arguments and runs the tokenizer check once for every served teacher.
The completion is scored after the student's prompt and after the teacher's, so two different templates must end
where the same continuation makes sense: a prompt that already opens a thinking block does not go with one that does
not.

A new method is one function:

```python
from nanodistillation import Method, Objective, PrivilegedContext, register

@register("my_method")
def my_method(top_k: int = 20):
    return Method(name="my_method", teacher="self", self_teacher="ema", view=PrivilegedContext(),
                  objective=Objective(mode="teacher_topk", alpha=0.5, top_k=top_k),
                  reference="where the idea comes from")
```

TRL's own trainers can draw their samples through this library, which is how they can use SGLang:

```python
from trl import GRPOTrainer
from nanodistillation.trl import rollout_func

trainer = GRPOTrainer(model=model, reward_funcs=reward, args=config, train_dataset=data,
                      rollout_func=rollout_func(SGLangServer("http://localhost:30000")))
```

## What each backend can do

| | `LocalModel` | `VLLMServer` | `SGLangServer` |
|---|---|---|---|
| Sample, with the log-probability of each sampled token | yes | yes | yes |
| Log-probability of the realized token under the teacher | yes | yes | yes |
| The teacher's own top-k | yes | yes | yes |
| Tokens the caller names, at every position | yes | no | yes |
| Full logits | yes | no | no |
| Its tokenizer compared with the student's (`check_tokenizer`) | not needed | yes, `/tokenize` | yes, `/tokenize` |

So `sampled_token` and `teacher_topk` objectives work everywhere, `full_logits` needs a teacher in this process, and
`student_topk` needs a local or an SGLang teacher. The step raises `NotImplementedError` with that explanation when a
recipe asks a backend for what it cannot return.

- **vLLM** is asked the way TRL 1.20's own client asks it: prompt plus completion as token ids to `/v1/completions`
  with `prompt_logprobs=k` and `max_tokens=1`.
- **SGLang** is asked through its native `/generate`: `input_ids`, `max_new_tokens=0`, `return_logprob`,
  `logprob_start_len`, `top_logprobs_num`, and `token_ids_logprob_rows` for tokens the caller names.
- **`nanodistillation.backends.fake.FakeServer`** answers both shapes from a model in this process. It is for tests and laptops.

## Kernels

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
- **CUDA** is compiled at first use by NVRTC through NVIDIA's `cuda-core` package, an optional dependency:
  `pip install "cuda-core[cu12]"` or `"cuda-core[cu13]"`, to match the CUDA of the PyTorch build. A tensor is passed
  by its address, nothing is copied, and the launch goes on PyTorch's device and current stream.
- **The PyTorch code stays**, as `kernels.reference_dense_divergence` and `kernels.reference_selected_logprob`: it is
  the fallback and what the tests compare with. Apple MPS tensors use it.

Where a kernel and the PyTorch path differ:

- float32 and float64 logits are read as they are; every other type (bfloat16, float16) is cast to float32 first. The
  PyTorch path casts everything to float32, float64 included.
- The float32 kernel is closer to a float64 reference than the float32 PyTorch path (3e-7 against 2e-5 on the
  gradient, as measured below), because it sums in double precision.
- Where a logit is minus infinity, a token with no probability, both give the same loss and the same finite
  gradient: that token's part of the sum is 0, and in the mixture the other distribution's part still counts.
- The top-k modes take the top-k on the logits, not on the log-probabilities. The order is the same; two logits that
  differ by less than the rounding of `log_softmax` can be picked differently.
- A token id outside the vocabulary is an `IndexError` in C. The CUDA build does not check: it returns the lowest
  float there.

Measured on an Apple-silicon CPU with two threads, float32, 256 rows, `examples/bench_kernels.py`. Peak is the memory
taken on top of the two tensors of logits, the gradient included; the ranges are three runs.

| Vocabulary | alpha | Path | Forward | Backward | Peak |
|---|---|---|---|---|---|
| 32,000 | 0.0 | kernel | 0.03 s | under 0.01 s | 31 MB |
| 32,000 | 0.0 | PyTorch | 0.02 s | under 0.01 s | 180 MB |
| 32,000 | 0.5 | kernel | 0.06 s | under 0.01 s | 31 MB |
| 32,000 | 0.5 | PyTorch | 0.05 s | 0.02 s | 555 MB |
| 152,000 | 0.0 | kernel | 0.16 to 0.18 s | 0.01 s | 149 MB |
| 152,000 | 0.0 | PyTorch | 0.09 to 0.11 s | 0.02 s | 854 MB |
| 152,000 | 0.5 | kernel | 0.28 to 0.33 s | 0.01 s | 149 MB |
| 152,000 | 0.5 | PyTorch | 0.23 to 0.28 s | 0.14 to 0.16 s | 2,635 MB |

When a gradient will be asked for, the kernel makes it in the same pass as the loss, so its forward column holds both
and its backward pass only scales what was kept. On this CPU the kernel takes 6 to 18 times less memory, and its peak
is the gradient itself. In time, forward plus backward, it is about one and a half times slower than PyTorch for
forward KL (0.17 to 0.19 s against 0.11 to 0.13 s at a vocabulary of 152,000) and about level for the mixture (0.29
to 0.34 s against 0.37 to 0.44 s): PyTorch's exponentials are vectorized and the kernel's are not. Nothing was
measured on a GPU.

**The CUDA kernels have not run on a GPU.** The machine they were written on has no NVIDIA GPU and no NVRTC. What
stands in for that, and what does not, is in "What is checked and what is not". The first thing to run on an NVIDIA
machine is `python -m pytest -m cuda`.

## Next to Miles

[Miles](https://miles.radixark.com/docs/advanced/on-policy-distillation) adds on-policy distillation to a
reinforcement-learning trainer on SGLang and Megatron. Its documentation and the module
`miles/rollout/on_policy_distillation.py` were read on 24 December 2026.

| | Miles | Here |
|---|---|---|
| What distillation is | a per-token reverse KL subtracted from the advantage of the RL estimator, `A_t - coef * KL_t` (coefficient 1.0 by default) | the whole loss; no reward term beside it |
| The estimate of the KL | on the sampled token, or on 16 tokens: the student's top-k, the teacher's, their intersection, union or symmetric difference, weighted by the student's probabilities, the teacher's, or equally | on the sampled token, the teacher's top-k, the student's top-k, or the whole vocabulary |
| Does the divergence have its own gradient | by its documentation no: it is a number in the advantage | yes for the top-k and whole-vocabulary modes; forward KL and the mixture as well as reverse KL |
| Teachers | behind SGLang, or loaded in the Megatron trainer; several, routed per sample, with a reserved `default` | in this process, behind vLLM or behind SGLang; several, routed per row, with a `default`; the student itself (starting weights, current weights, moving average) shown more than the student |
| Scale | a distributed trainer on Megatron with rollouts from SGLang | one process |

Taken from Miles: the default teacher. Taken from the paper Miles cites for its top-k estimate (arXiv 2604.13016):
the recipe `opd_student_topk`, which is that paper's equation 5 as a loss. Not taken: the top-k estimate as a reward.
A number that depends only on the tokens before position t, attached to the token sampled at t, gives no gradient in
expectation at t; it needs returns over later tokens to act, and this library has no estimator of returns. How Miles'
trainer uses the number was not read.

## Models

What was read on the model cards and configuration files on 24 December 2026, and what follows for this library.
No weights were downloaded and none of these models was run.

| | Qwen4-35B-A3B | Inkling-2-Mini | Inkling-2-Small |
|---|---|---|---|
| Repository | `Qwen/Qwen4-35B-A3B` | `thinkingmachines/Inkling-2-Mini` | `thinkingmachines/Inkling-2-Small`, `-MXFP8` |
| Licence | Apache-2.0 | Apache-2.0 | Apache-2.0 |
| Size | 35B parameters, 3B active | 26.4B, 3.4B active | 594B, 17B active |
| Class in transformers 5.27 | `Qwen4MoeForConditionalGeneration`; text only, `Qwen4MoeForCausalLM` | `Inkling2LoopForConditionalGeneration`; text only, `Inkling2LoopForCausalLM` | `Inkling2ForConditionalGeneration`; text only, `Inkling2ForCausalLM` |
| Vocabulary | 248,320 | 201,024, of which the model scores the first 200,058 | as Mini |
| End tokens | two: 248046 (`<\|im_end\|>`) and 248044 | 200006 | 200006 |
| Thinking | `reasoning_effort`: `xhigh`, `high` (default), `low`, `off` | `reasoning_effort`: `none` to `max`, or a number from 0 to 0.99 (default 0.9); the lowest does not switch reasoning off entirely | not read |
| Tokenizer | its own code on the card, `trust_remote_code=True` | no class of its own in transformers 5.27; what `AutoTokenizer` returns was not tried | as Mini |
| Served by | vLLM and SGLang, by its card | vLLM and SGLang, by its card | vLLM, by vLLM's recipe; nothing found for SGLang |

- **As a served teacher** each works with every recipe that a served teacher supports, since only token ids and
  log-probabilities cross the wire. The student needs the teacher's tokenizer, so the student is a model of the same
  family; `check_tokenizer` is the guard. Inkling-2-Small is a teacher only: it needs hundreds of gigabytes of GPU
  memory.
- **As a student in this process** the model has to return logits over the vocabulary for `input_ids` and support
  `generate`. The text-only classes of both families do, with random weights of toy size, for `opd`, `gkd`,
  `opd_student_topk` and `sdft`. `AutoModelForCausalLM` maps Qwen 4's configuration to the text-only class and has no
  entry for Inkling 2's, whose class is named directly. Whether the published checkpoints load into the text-only
  classes, and whether the quantized Inkling weights can be trained, was not tried.
- **Thinking** is a chat-template argument: `chat_template_kwargs={"reasoning_effort": "off"}`. Qwen 4's generation
  prompt ends with an opened `<think>` when thinking is on, so student and teacher need the same setting there.
  Inkling 2's template writes the effort into a system line and opens nothing; the model writes its own turn marker.
- **End tokens** are read from the tokenizer and from the model's generation configuration, so Qwen 4 stops at
  either of its two.

## What this adds to TRL, and what it does not

TRL 1.20 already ships trainers for most of these methods. This library does not replace them. It adds:

- **one step for all methods**, so that a new method is a recipe of a few lines and not a new trainer;
- **SGLang**, which TRL does not use (no mention of it in TRL 1.20's source);
- **a served teacher projected onto the student's own top-k tokens**, through SGLang's `token_ids_logprob_rows`.
  TRL's served paths work on the teacher's top-k or on the realized token;
- **a recipe for OPSD**, for which TRL has no trainer;
- **a fake server**, so that the whole loop can be tested without a GPU.

It does not have what TRL's trainers have: distributed training, weight synchronisation with a vLLM server, vLLM in the
trainer's process, adapter-aware teachers, tool-calling environments, asynchronous rollout workers, vision models.
A student that is sampled from a server must have its current weights there; this library only offers
`SGLangServer.update_weights_from_disk` and `load_lora_adapter`, and leaves the timing to the caller.

## What is checked and what is not

Checked by the tests (`.venv/bin/python -m pytest -q`: 120 pass in about 20 seconds on a CPU, and 42 that need an
NVIDIA GPU are skipped without one). The same 120 pass with `NANODISTILLATION_KERNELS=off`.

- the objectives return the same numbers as TRL 1.20's own helpers for full-vocabulary, top-k and realized-token
  losses, at forward KL, reverse KL and the mixture;
- the gradient of the realized-token loss equals the gradient of the exact reverse KL in expectation;
- a teacher gives the same log-probabilities, and a method the same loss, whether it runs in this process, behind the
  vLLM-shaped server or behind the SGLang-shaped one;
- every recipe runs a step, gives the student a gradient and leaves the teacher's weights alone;
- the trainer trains for a few steps with a self-teacher and with a served teacher, and a moving-average teacher moves;
- the TRL trainers and config fields named by `trl_equivalent` exist in the installed TRL;
- TRL's own `GRPOTrainer` trains a step with its samples drawn through `rollout_func` from an SGLang-shaped server;
- SDPO shows each sample the demonstration TRL's trainer would show it, on random rewards and group sizes;
- with the teacher at the student's own weights the realized-token loss gives no update, at any sampling temperature
  and any objective temperature;
- a teacher log-probability missing at a sampled token is an error, not a loss;
- chat-template arguments reach the student's prompt and the teacher's separately, sampling stops at every end token,
  a served teacher with another tokenizer is refused, a router sends unknown rows to its default teacher, and
  `opd_student_topk` equals equation 5 of arXiv 2604.13016 computed by hand.

The kernels, on the CPU:

- **Against the PyTorch code.** Loss and gradient of both kernels equal the reference computed in float64, within
  `tol * (1 + |value|)` with a `tol` of 5e-6 for the float32 build and 1e-12 for the float64 build, at alpha 0, 0.1,
  0.5, 0.9 and 1, with and without the cap, at temperature 1 and 0.7, for vocabularies of 1, 2, 7, 48, 1,000 and
  50,000, for row counts that do not divide the thread count, with masked rows, with logits of minus infinity, and
  with logits around 3e4, around -3e4 and of the order of 1e30. The largest error measured for the float32 build is
  3e-7.
- **Gradients.** `torch.autograd.gradcheck` passes on the float64 build; each row's gradient sums to zero over the
  vocabulary; adding a constant to a row's logits changes nothing; the divergence is zero when student equals teacher
  and positive otherwise; a masked row gets a gradient of exactly zero.
- **Every objective and a whole step** give the same loss and the same gradient with the kernels and without.
- **Building.** Two threads that use the kernels for the first time at once get one library; without a compiler, and
  with a compiler that fails, PyTorch runs with one warning; Apple MPS tensors use PyTorch.
- **The tests can fail.** Eleven defects were put into `nd_kernels.h` one at a time (a wrong sign, a missing
  temperature, a wrong adjoint, a thread that reads a neighbour's slot, and so on); the tests caught each.

The CUDA kernels, without a GPU:

- **The same numerics.** The CUDA build includes the header the C build includes, so the arithmetic that was checked
  above is the arithmetic a GPU would run. What is CUDA-only is the scaffolding: a block per row, a thread's share of
  the row, shared memory, and the barriers between phases.
- **The scaffolding, played.** A stand-in (`tests/kernels/cuda_on_cpu.cpp`) compiles `nd_cuda.cu` itself for the CPU
  with a block of T threads. With the threads of each phase run forward, in reverse and in three shuffled orders, the
  results are bit for bit the same for T of 1, 2, 3, 8, 32 and 256, with every slot starting as NaN; a block of one
  thread equals the C kernel bit for bit, and larger blocks agree with it within the tolerances above.
- **The scaffolding, on real threads.** The kernel entries run as T host threads that wait for each other at every
  `__syncthreads()`: the same bits as the played phases. ThreadSanitizer reports no race with the barriers and
  reports races when they are taken away.
- **The text given to NVRTC** passes clang's CUDA mode (`-x cuda --cuda-host-only -fsyntax-only`) with a 16-line
  header standing in for the CUDA runtime's declarations; device code that calls a host function, or a phase without
  `__device__`, is rejected by the same check.
- **The Python side**, with only the launch replaced by the stand-in: the arguments arrive in the order and with the
  C types that the kernels declare, and the results are right.

Not checked:

- **The CUDA kernels have not run on a GPU.** Not checked, and only a GPU can settle them: that NVRTC compiles the
  source (clang's CUDA mode is not NVRTC, and whether NVRTC declares `exp`, `log`, `expf` and `logf` without an
  include was not confirmed in its documentation); every call into `cuda-core` (written from its documentation, never
  executed); that the launch shares PyTorch's context and stream correctly, also with several GPUs; float32 results
  on a GPU, where fused multiply-add can change the last bits; speed and memory. `python -m pytest -m cuda` runs 42
  tests for this on a machine with an NVIDIA GPU and `cuda-core`.
- The kernels were built and run with Apple clang on one Apple-silicon Mac. No Linux, no gcc, no Windows (where the
  C build is not expected to work: the flags are those of gcc and clang).
- `check_tokenizer` was tried against the fake server only. SGLang's `/tokenize` fields are from its documentation;
  vLLM's are from its API reference as a search engine summarised it, and were not read on the page.
- None of the models in "Models" was loaded or run; the facts there are from their cards and configuration files.

- **No real vLLM or SGLang server was used.** The vLLM client follows TRL's client; the SGLang client follows the
  documentation and the source of SGLang's main branch as read on 24 December 2026. Whether SGLang reports a value for
  the first scored position, and whether it applies temperature to input log-probabilities, is unverified; the client
  reads the last entries and refuses a temperature other than 1.
- **No real model was trained.** The models in the tests are random, with two layers and a vocabulary of 48.
- **The recipes follow TRL's source, and the papers only where a claim was checked on the paper's page.** Checked
  there: OPSD's frozen starting weights, forward KL and cap; SDFT's moving-average teacher and forward KL; SDPO's
  Jensen-Shannon form on the top K with a tail; MOPD's clip at 5; the on-policy distillation post's reverse KL on the
  sampled token. Not checked: `iw_opd`, which uses the formula in TRL's implementation; the papers' prompt templates,
  which are not reproduced; the value of OPSD's cap, which the paper does not give. `sdpo` and `sdpo_paper` have only
  the distillation term, and `mopd` only the paper's policy-gradient form.
- Memory: a `base` or `ema` self-teacher is a second copy of the model.

One measurement, on the toy in `examples/try_on_cpu.py` (a random student and a sharpened random teacher, 80 steps):
the realized-token objective did not move with 4 samples a step and learned with 64, while the top-k objective learned
with 4. The realized-token estimate is unbiased and noisy, so it needs many tokens per step.

| Recipe | Samples a step | Reverse KL to the teacher, before | after 80 steps |
|---|---|---|---|
| `opd_topk` | 4 | 0.634 | 0.122 |
| `opd` | 4 | 0.634 | 0.632 |
| `opd` | 64 | 0.634 | 0.088 |
| `iw_opd` | 64 | 0.634 | 0.089 |

## Review of 24 December 2026

The code was read again against TRL 1.20's trainers and each method's description. Three defects were found, shown by
a probe, fixed and put under test:

| Defect | Effect | Now |
|---|---|---|
| SDPO gave a successful attempt no demonstration | With two successes in a group, both were left out of the loss; TRL and the paper show each the other | `pick_solutions` follows TRL's rule |
| Local sampling recorded log-probabilities after temperature, top-k and top-p | At a sampling temperature other than 1 the realized-token loss pushed a student away from a teacher it already equalled (gradient norm 0.054 on the toy at 0.7, where it must be 0) | The model's own log-probabilities are recorded (`sample_logprobs="raw"`); a served teacher is asked at the objective's temperature |
| A teacher log-probability missing at a sampled token gave a loss of minus infinity | A broken server setup would have trained on nonsense | An error, as in TRL |

At the default settings (temperature 1, no top-k or top-p) only the first changed any number.

Where each recipe stops short of its source:

| Recipe | Matches | Missing |
|---|---|---|
| `opd` | Loss and estimator of the post; several samples per prompt | Starting from a fine-tuned checkpoint is the user's job; keeping a served sampler's weights current is not automated |
| `gkd` | The divergence, at every beta | The paper's mixing of student samples with a fixed dataset (its lambda); TRL lacks it too |
| `opd_topk` | TRL's served-teacher loss | It is TRL's construction, not a paper's |
| `iw_opd` | TRL's formula, line for line | The paper was not read |
| `mopd` | Routing by domain, the log-ratio advantage, the clip at 5, the token mean | The top-64 form with its correction term; training the specialists; the second round |
| `sdft`, `sdpo` | TRL's defaults, read from its config classes | They are TRL's settings, not the papers' |
| `sdft_paper` | Moving-average teacher, forward KL over the vocabulary, skipped leading tokens | The paper's prompt template; the number of skipped tokens, which it does not give |
| `opsd` | Frozen starting weights, forward KL, the cap on each term | The paper's template; thinking on for the teacher and off for the student; the cap's value, which it does not give |
| `sdpo_paper` | Jensen-Shannon on the student's top 100 with a tail, a successful sibling as demonstration, a moving-average teacher | Feedback written by the environment for each attempt (here it is a dataset column, as in TRL); the mix with a policy-gradient loss; interpolation with the first teacher |

A second toy run (random two-layer models, 80 steps, 16 prompts with 4 samples each) trained every recipe and
measured the gap `mean(log p_student - log p_teacher)` on the sampled tokens. It fell for all ten. For the
self-teaching recipes it says little: a random model hardly uses the extra context, so the gap starts near zero.

| Recipe | Gap, first 10 steps | Gap, last 10 steps |
|---|---|---|
| `gkd` | 0.065 | 0.001 |
| `opd` | 0.086 | 0.008 |
| `iw_opd` | 0.085 | 0.009 |
| `opd_topk` | 0.079 | 0.037 |
| `mopd` | 0.097 | 0.039 |
| `sdft`, `sdft_paper`, `opsd` | 0.003 | 0.000 |
| `sdpo` | 0.006 | 0.000 |
| `sdpo_paper` | 0.006 | 0.001 |

None of this reproduces a number from a paper. That needs a real model, a real task and a GPU.

## What a full library would contain

Ten parts a complete library for this family of methods would have, and where this version stands:

| Part | Here |
|---|---|
| Rollout source: live, stale, cached or mixed samples | Partly. Live samples from this process or a server; samples drawn elsewhere can be passed in. No weight-version tags, no mixing with a dataset. |
| Context builder: a student view and a teacher view | Yes: `SameContext`, `PrivilegedContext`, `Reprompt`. |
| Scorer protocol with local, vLLM and SGLang backends | Yes. No Tinker backend; no hidden states or routed experts in the record. |
| Router and aggregator | Partly. One teacher per row, with a default. No per-token weights, no domain normalisation, no random-subset scoring. |
| Teacher state: frozen, live, moving average | Yes. No interpolation with the initial teacher, no scheduled refresh. |
| Divergences and estimators | Yes: forward, reverse and the mixture; whole vocabulary, top-k with a tail, realized token; three clips. No baselines. |
| Advantage composer | Partly. Teacher log-ratio with clip and position weights. No mix with a verifier's reward or an RL advantage, which is what Miles does. |
| Token masks and weights | Partly. Leading tokens can be skipped. No spans, no per-domain budgets. |
| Tokenizer guard | Partly. A local teacher with another vocabulary size is refused. A served teacher's `/tokenize` is compared with the student's tokenizer on a few texts and the special tokens. |
| Diagnostics | Partly. Mean student and teacher log-probability, length, the share of tokens the teacher did not report. |

## Layout

```
src/nanodistillation/
  signals.py      TeacherSignal: what a teacher says about a batch, dense or sparse
  objectives.py   the divergences and the Objective that picks one
  views.py        what the teacher is shown
  teachers.py     SelfTeacher (base, live, ema) and Router (one teacher per row)
  methods.py      the recipes and the registry
  step.py         distill_step: sample, score, compare
  trainer.py      NanoDistillationTrainer, a transformers.Trainer
  trl.py          rollout_func and trl_equivalent
  backends/       LocalModel, VLLMServer, SGLangServer, FakeServer, check_tokenizer
  kernels/        the loss over the vocabulary in C and CUDA: nd_kernels.h (the numerics), nd_cpu.c, nd_cuda.cu,
                  and the Python that builds, loads and falls back
tests/            162 tests, 42 of them for an NVIDIA GPU; tests/kernels/ holds the CPU stand-in for a CUDA block
examples/         try_on_cpu.py, bench_kernels.py
```

## Developing

```
git clone https://github.com/dtunai/nanodistillation
cd nanodistillation
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest -q
.venv/bin/python examples/try_on_cpu.py
```

Written against torch 2.16.0, transformers 5.27.1 and trl 1.20.0. Every push and pull request runs the tests on
Python 3.11, 3.12 and 3.13 and builds the package.

## Versions and releases

The version is the git tag: `v0.1.0` builds `0.1.0`, and nothing in the source is edited to change it. Pushing a tag
tests, builds and publishes that version as a GitHub release with the wheel and the source archive.
[CHANGELOG.md](CHANGELOG.md) lists what changed; [RELEASING.md](RELEASING.md) has the steps and the one-time setup
for PyPI.

## Licence

Apache-2.0. See [LICENSE](LICENSE).
