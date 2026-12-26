# Changelog

What changed in each version, newest first. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html). While the version starts with 0,
a minor version may change the API.

## Unreleased

### Added

- One step for a family of on-policy distillation methods: the student samples, a teacher scores, an objective compares.
- Ten recipes: `opd`, `gkd`, `opd_topk`, `iw_opd`, `mopd`, `sdft`, `sdft_paper`, `opsd`, `sdpo`, `sdpo_paper`.
- Teachers in this process, behind vLLM and behind SGLang, and a fake server that answers in both shapes for tests.
- `NanoDistillationTrainer`, a `transformers.Trainer`, and a bridge that lets TRL's trainers sample through this library.
- Versions from git tags, tests on every push and pull request, and releases built by a tag.
- C and CUDA kernels for the loss over the vocabulary, on by default with PyTorch as the fallback: `kernels.dense_divergence` and `kernels.selected_logprob`, each with an analytic gradient. `NANODISTILLATION_KERNELS` chooses; `kernels.status()` reports. The CUDA build is experimental.
- Recipe `opd_student_topk`: reverse KL on the student's top-k tokens, both sides renormalized (arXiv 2604.13016, equation 5).
- Chat-template arguments for the student's and the teacher's prompt (a thinking switch, for example), several end tokens, and a check that a served teacher has the student's tokenizer.
- `Router`: a teacher named `default` takes rows whose teacher name is missing or unknown.
- `unregister(name)` takes a recipe out of the registry.
- Documentation in `docs/`, a `CONTRIBUTING.md`, type information (`py.typed`), and Ruff for linting and formatting, checked in CI.
- Tinker (experimental): `backends.TinkerModel`, a Tinker sampling client as a sampler and a scorer, and `integrations.tinker.TinkerStudent`, which trains a student that lives on Tinker with the same recipes and the same loss, through `importance_sampling` or `forward_backward_custom`. `testing.fake_tinker` stands in for the SDK. Install with `nanodistillation[tinker]`.
- `Rollouts.logprobs_are_raw` says whether a sampler's recorded log-probabilities are the model's own; `VLLMServer(logprobs_mode=...)` and `SGLangServer(original_logprobs=...)` say what the server reports. `Rollouts.top_ids` carries a sampler's top tokens.
- `step.prepare` and `step.ask_teacher`, the two halves of a step that do not depend on where the student trains; `Objective.per_token_on_logprobs`, the losses from log-probabilities instead of logits; `objectives.support_divergence`, `support_loss`, `realized_token_loss` and `realized_token_advantage`.
- `SGLangServer(admin_api_key=...)` for `update_weights_from_disk`, which SGLang answers only with its admin key.
- Multi-GPU training support (`distributed.py`): DDP, FSDP (v1 and v2), DeepSpeed and `device_map="auto"` unwrapping and device placement for `distill_step`, `LocalModel`, `SelfTeacher` (`device=` / `NanoDistillationTrainer(..., teacher_device=...)`) and `NanoDistillationTrainer`; deadlock-safe zero-loss forward pass when a distributed rank keeps no rows; KV-cached generation with `gradient_checkpointing=True`; per-device CUDA kernel error tracking and active-device probing.
- Real GPU examples in `examples/`: `opd_served_teacher.py` (SGLang/vLLM, 1 GPU or `torchrun` DDP/FSDP), `distill_local_gpu.py` (1 GPU, 2 GPUs, `device_map="auto"` or DDP), `self_distill_gpu.py` (`sdft`, `opsd`, `sdpo` on 1+ GPUs), and a CUDA GPU kernel benchmark in `bench_kernels.py`.
- Optional lightweight weight sync (`WeightSync`, `sync_weights`, `NanoDistillationTrainer(..., sync_sampler_steps=..., sampler_sync=...)`) to keep a served `SGLangServer` (`disk` / `lora`) or `VLLMServer` (`lora` / `nccl`) rollout server on-policy across single-GPU and multi-GPU (DDP/FSDP/DeepSpeed) runs; added `unload_lora_adapter` and `flush_cache` to `SGLangServer`, and `load_lora_adapter`, `unload_lora_adapter` and `reset_prefix_cache` to `VLLMServer`.

### Fixed

- An objective on the student's top tokens (`student_topk`: `sdft`, `sdpo_paper`, `opd_student_topk`) divided the logits of a teacher in this process by the objective's temperature twice. `TeacherSignal.logits` are now always the model's own, and the temperature is applied once. At temperature 1 nothing changes.
- A teacher behind vLLM was asked for log-probabilities at the objective's temperature, which vLLM does not apply at prompt positions: the numbers came back at temperature 1. `VLLMServer.score` now refuses a temperature other than 1, as `SGLangServer.score` does.
- The log-probabilities an SGLang sampler records are taken after the temperature, and the step read them as the model's own. They are now used only where they are the same number, and the student's own are taken from its forward pass otherwise.
- `LocalModel.sample` kept two tensors of the size of the vocabulary for every generated token and used one.
- The mean over the completion tokens multiplied padded positions by zero, which lets a NaN or an infinity through; it now leaves them out.
- A teacher that answers for fewer positions than the completion has, or reports no tokens at a position, is an error that names its cause. Before, the first failed on a tensor shape and the second counted as a loss of zero.
- The CUDA build passes scalars to the kernels as NumPy scalars, the form cuda.core documents, instead of ctypes scalars.
- `Objective` with `mode="sampled_token"` and `is_clip` set (such as `sdpo`) now computes the reverse-KL advantage against the current student policy rather than the stale rollout policy, keeping the exact fixed point `student == teacher` and unbiased importance-sampled reverse-KL expectation on off-policy rollouts.
- `support_divergence` / `support_loss` (`opd_topk`, `student_topk`, `sdft`, `sdpo_paper`) no longer clamp finite student log-probabilities at `log(1e-30)` (which zeroed gradients on confident errors) and keep `-1` padded candidate slots masked at `-inf` instead of turning them into `1e-30` probability mass.

### Changed

- The package is laid out in sub-packages: `methods`, `objectives`, `teachers`, `backends`, `kernels`, `training`, `integrations` and `testing`. `nanodistillation.trl` is now `nanodistillation.integrations.trl`, and `nanodistillation.backends.fake.FakeServer` is `nanodistillation.testing.FakeServer`. The names imported from `nanodistillation` and from `nanodistillation.backends` are unchanged.
- Where a distribution gives a token no probability, that token's part of a divergence is 0 and, in the mixture, the other distribution's part still counts. Before, the mixture dropped the whole entry and the gradient could be NaN.
- Removed the toy CPU fake-server example (`examples/try_on_cpu.py`) and replaced the CPU-only `examples/bench_kernels.py` with a CUDA GPU benchmark.
