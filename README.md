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
nd.available()   # ['gkd', 'iw_opd', 'mopd', 'opd', 'opd_topk', 'opsd', 'sdft', 'sdft_paper', 'sdpo', 'sdpo_paper']
```

| Recipe | Teacher | Shown to the teacher | Objective | Source | Same method in TRL 1.20 |
|---|---|---|---|---|---|
| `opd` | another model | the same prompt | reverse KL on the realized token | Thinking Machines Lab, "On-Policy Distillation", 2025 | nearest: `ServerDistillationTrainer` |
| `gkd` | another model, in this process | the same prompt | generalized JSD over the vocabulary | arXiv 2306.13649 | `DistillationTrainer` |
| `opd_topk` | another model, usually served | the same prompt | divergence on the teacher's top-k, with a tail bucket | a served teacher returns only its top-k | `AsyncDistillationTrainer` |
| `iw_opd` | another model | the same prompt | realized-token reverse KL, weighted by position | arXiv 2606.22600 | `IWOPDTrainer` |
| `mopd` | one of several, by `teacher_id` | the same prompt | reverse KL on the realized token, advantage clipped at 5 | arXiv 2606.30406 (its third stage) | `DistillationTrainer` with a dict of teachers |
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
recipe, or None for `opsd`. The defaults of `sdft`, `sdpo`, `iw_opd`, `opd_topk` and `opd` are TRL's defaults, and a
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
`teacher_id` for routed teachers.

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

So `sampled_token` and `teacher_topk` objectives work everywhere, `full_logits` needs a teacher in this process, and
`student_topk` needs a local or an SGLang teacher. The step raises `NotImplementedError` with that explanation when a
recipe asks a backend for what it cannot return.

- **vLLM** is asked the way TRL 1.20's own client asks it: prompt plus completion as token ids to `/v1/completions`
  with `prompt_logprobs=k` and `max_tokens=1`.
- **SGLang** is asked through its native `/generate`: `input_ids`, `max_new_tokens=0`, `return_logprob`,
  `logprob_start_len`, `top_logprobs_num`, and `token_ids_logprob_rows` for tokens the caller names.
- **`nanodistillation.backends.fake.FakeServer`** answers both shapes from a model in this process. It is for tests and laptops.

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

Checked by the tests (`.venv/bin/python -m pytest -q`, 58 tests, about 12 seconds on a CPU):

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
- a teacher log-probability missing at a sampled token is an error, not a loss.

Not checked:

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
| Router and aggregator | Partly. One teacher per row. No per-token weights, no domain normalisation, no random-subset scoring. |
| Teacher state: frozen, live, moving average | Yes. No interpolation with the initial teacher, no scheduled refresh. |
| Divergences and estimators | Yes: forward, reverse and the mixture; whole vocabulary, top-k with a tail, realized token; three clips. No baselines. |
| Advantage composer | Partly. Teacher log-ratio with clip and position weights. No mix with a verifier's reward. |
| Token masks and weights | Partly. Leading tokens can be skipped. No spans, no per-domain budgets. |
| Tokenizer guard | Barely. A local teacher with another vocabulary size is refused. A served teacher is not checked. |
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
  backends/       LocalModel, VLLMServer, SGLangServer, FakeServer
tests/            58 tests
examples/         try_on_cpu.py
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
