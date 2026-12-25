<p align="center">
  <img src="https://raw.githubusercontent.com/dtunai/nanodistillation/main/assets/banner.svg" alt="nanodistillation: on-policy distillation and self-distillation for language models" width="100%">
</p>

<p align="center">
  <a href="https://github.com/dtunai/nanodistillation/actions/workflows/ci.yml"><img src="https://github.com/dtunai/nanodistillation/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/dtunai/nanodistillation/releases"><img src="https://img.shields.io/github/v/release/dtunai/nanodistillation?include_prereleases&label=release" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-Apache--2.0-blue" alt="Licence: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue" alt="Python 3.11, 3.12, 3.13">
</p>

<p align="center">
  <a href="https://github.com/dtunai/nanodistillation/blob/main/assets/nanodistillation.mp4">
    <img src="https://raw.githubusercontent.com/dtunai/nanodistillation/main/assets/nanodistillation.gif" alt="One training step on a small example, then how opd, mopd, sdft, sdpo and opsd are wired" width="640">
  </a>
</p>

A training framework for on-policy distillation and self-distillation of language models. One step, many methods,
with Hugging Face TRL, vLLM, SGLang and Tinker.

The aim is a complete framework for this family: every published method as a recipe, every way of running a teacher,
and the tooling around them. The [roadmap](https://github.com/dtunai/nanodistillation/blob/main/docs/roadmap.md) says where this version stands.

**Status:** alpha, not yet released. The API may still change.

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

Where the teacher runs is a fifth, separate choice: in this process, behind vLLM, behind SGLang, or on Tinker.
The student can live on Tinker too.

## Quick start

One step, by hand:

```python
import nanodistillation as nd
from nanodistillation.backends import LocalModel, VLLMServer, SGLangServer

teacher = SGLangServer(
    "http://localhost:30000"
)  # or VLLMServer("http://localhost:8001"), or LocalModel(model, pad_id, eos_id)
rows = [{"prompt": [{"role": "user", "content": "What is 17 * 23?"}]}]

loss, metrics = nd.distill_step(student, tokenizer, rows, nd.get("opd"), teacher=teacher, max_completion_length=256)
loss.backward()
```

With a `transformers.Trainer`:

```python
from nanodistillation import NanoDistillationTrainer

trainer = NanoDistillationTrainer(
    student, training_args, dataset, tokenizer, "sdft"
)  # the student teaches itself; dataset has prompt and privileged_context
trainer.train()
```

The dataset columns are TRL's: `prompt` (text or chat messages), `privileged_context` for self-teaching methods,
`teacher_id` for routed teachers. A row whose `teacher_id` is missing or names no teacher goes to the teacher
registered as `"default"`, when there is one.

A chat model with a thinking switch, more than one end token, and a teacher on a server:

```python
from nanodistillation.backends import check_tokenizer

check_tokenizer(teacher, tokenizer)  # the server's /tokenize against the student's tokenizer; ValueError if they differ
loss, metrics = nd.distill_step(
    student,
    tokenizer,
    rows,
    nd.get("opd"),
    teacher=teacher,
    chat_template_kwargs={"reasoning_effort": "low"},  # arguments of the chat template, for the student's prompt
    teacher_chat_template_kwargs=None,  # None: the teacher's prompt gets the same; a dict: its own
    stop_token_ids=None,  # None: the tokenizer's end token and those of student.generation_config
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
    return Method(
        name="my_method",
        teacher="self",
        self_teacher="ema",
        view=PrivilegedContext(),
        objective=Objective(mode="teacher_topk", alpha=0.5, top_k=top_k),
        reference="where the idea comes from",
    )
```

TRL's own trainers can draw their samples through this library, which is how they can use SGLang:

```python
from trl import GRPOTrainer
from nanodistillation.integrations.trl import rollout_func

trainer = GRPOTrainer(
    model=model,
    reward_funcs=reward,
    args=config,
    train_dataset=data,
    rollout_func=rollout_func(SGLangServer("http://localhost:30000")),
)
```

A student on [Tinker](https://tinker-docs.thinkingmachines.ai/) (experimental) is trained with the same recipes and
the same loss, through Tinker's own training calls:

```python
import tinker
from nanodistillation.backends import TinkerModel
from nanodistillation.integrations.tinker import TinkerStudent

service = tinker.ServiceClient()
training = service.create_lora_training_client(base_model="thinkingmachines/Inkling-2-Mini-Base", rank=32).result()
teacher = TinkerModel(service.create_sampling_client(base_model="thinkingmachines/Inkling-2-Small").result())
student = TinkerStudent(training)
metrics = student.distill_step(training.get_tokenizer(), rows, nd.get("opd"), teacher=teacher, learning_rate=1e-4)
```

More in [docs/tinker.md](https://github.com/dtunai/nanodistillation/blob/main/docs/tinker.md).

## Methods

```python
import nanodistillation as nd

nd.available()  # ['gkd', 'iw_opd', 'mopd', 'opd', 'opd_student_topk', 'opd_topk', 'opsd', 'sdft', 'sdft_paper', 'sdpo', 'sdpo_paper']
```

| Recipe | Teacher | Objective |
|---|---|---|
| `opd` | another model | reverse KL on the realized token |
| `gkd` | another model, in this process | generalized Jensen-Shannon over the vocabulary |
| `opd_topk` | another model, usually served | divergence on the teacher's top-k, with a tail |
| `opd_student_topk` | another model | reverse KL on the student's top-k |
| `iw_opd` | another model | realized-token reverse KL, weighted by position |
| `mopd` | one of several, by `teacher_id` | realized-token reverse KL, advantage clipped |
| `sdft`, `sdft_paper` | the student itself, shown a demonstration | mixture on the student's top-k; forward KL over the vocabulary |
| `opsd` | the student at its starting weights, shown a reference solution | forward KL over the vocabulary, each term capped |
| `sdpo`, `sdpo_paper` | the student itself, shown a successful attempt and feedback | realized-token reverse KL; Jensen-Shannon on the student's top-k |

Sources, the matching TRL trainers and what each recipe covers are in [docs/methods.md](https://github.com/dtunai/nanodistillation/blob/main/docs/methods.md).

## Backends

| | `LocalModel` | `VLLMServer` | `SGLangServer` | `TinkerModel` |
|---|---|---|---|---|
| Sample, with the log-probability of each sampled token | yes | yes | yes | yes |
| Log-probability of the realized token under the teacher | yes | yes | yes | yes |
| The teacher's own top-k | yes | yes | yes | yes |
| Tokens the caller names, at every position | yes | no | yes | yes |
| Full logits | yes | no | no | no |
| An objective at a temperature other than 1 | yes | no | no | no |
| Its tokenizer compared with the student's (`check_tokenizer`) | not needed | yes, `/tokenize` | yes, `/tokenize` | yes |

More in [docs/backends.md](https://github.com/dtunai/nanodistillation/blob/main/docs/backends.md).

## Kernels

The loss over the vocabulary runs in C for CPU tensors and in CUDA (experimental) for CUDA tensors, with an analytic
gradient and no tensor of the size of the logits beyond the gradient itself. The kernels are on by default and fall
back to PyTorch where they cannot be built. `NANODISTILLATION_KERNELS` (`auto`, `off`, `c`, `cuda`) chooses, and
`nanodistillation.kernels.status()` says which build is in use. The CUDA build needs `pip install
"nanodistillation[cuda12]"` or `"nanodistillation[cuda13]"`. More in [docs/kernels.md](https://github.com/dtunai/nanodistillation/blob/main/docs/kernels.md).

## Multi-GPU and examples

`NanoDistillationTrainer` runs on a single GPU or across multiple GPUs with `torchrun` / Accelerate (DDP, FSDP v1/v2,
DeepSpeed), `device_map="auto"` model sharding, a local teacher or `SelfTeacher` placed on another GPU
(`teacher_device="cuda:1"`), or a teacher served behind SGLang / vLLM:

```bash
# Student trained across GPUs 0-3 (DDP), teacher served behind SGLang on GPUs 4-7
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 examples/opd_served_teacher.py \
  --student Qwen/Qwen3-1.7B --backend sglang --teacher-url http://localhost:30000 --method opd_topk
```

Ready-to-run GPU scripts for served teachers, local teachers (`gkd`), self-distillation (`sdft`, `opsd`, `sdpo`) and
CUDA kernel benchmarks live in [examples/](https://github.com/dtunai/nanodistillation/blob/main/examples/README.md).

## Documentation

- [Methods](https://github.com/dtunai/nanodistillation/blob/main/docs/methods.md): every recipe, its source and what it covers
- [Backends](https://github.com/dtunai/nanodistillation/blob/main/docs/backends.md): what a local, a vLLM, an SGLang and a Tinker teacher can return
- [Tinker](https://github.com/dtunai/nanodistillation/blob/main/docs/tinker.md): a teacher and a student on Tinker
- [Kernels](https://github.com/dtunai/nanodistillation/blob/main/docs/kernels.md): the C and CUDA kernels and how they are built
- [Models](https://github.com/dtunai/nanodistillation/blob/main/docs/models.md): Qwen 4 and Inkling 2 as teachers and students
- [Next to other libraries](https://github.com/dtunai/nanodistillation/blob/main/docs/comparisons.md): Miles, NVIDIA NeMo RL and Hugging Face TRL
- [Testing](https://github.com/dtunai/nanodistillation/blob/main/docs/testing.md): what the suite holds the library to, and the GPU tests
- [Roadmap](https://github.com/dtunai/nanodistillation/blob/main/docs/roadmap.md) and [layout](https://github.com/dtunai/nanodistillation/blob/main/docs/layout.md) of the source

## Developing

```
git clone https://github.com/dtunai/nanodistillation
cd nanodistillation
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest -q
```

[CONTRIBUTING.md](https://github.com/dtunai/nanodistillation/blob/main/CONTRIBUTING.md) says where a new method, loss, backend or kernel goes, and how to lint and format.

Written against torch 2.16.0, transformers 5.27.1 and trl 1.20.0. Every push and pull request runs the tests on
Python 3.11, 3.12 and 3.13 and builds the package.

## Versions and releases

The version is the git tag: `v0.1.0` builds `0.1.0`, and nothing in the source is edited to change it. Pushing a tag
tests, builds and publishes that version as a GitHub release with the wheel and the source archive.
[CHANGELOG.md](CHANGELOG.md) lists what changed; [RELEASING.md](RELEASING.md) has the steps and the one-time setup
for PyPI.

## Licence

Apache-2.0. See [LICENSE](LICENSE).
