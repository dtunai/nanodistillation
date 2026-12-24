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

### Changed

- The package is laid out in sub-packages: `methods`, `objectives`, `teachers`, `backends`, `kernels`, `training`, `integrations` and `testing`. `nanodistillation.trl` is now `nanodistillation.integrations.trl`, and `nanodistillation.backends.fake.FakeServer` is `nanodistillation.testing.FakeServer`. The names imported from `nanodistillation` and from `nanodistillation.backends` are unchanged.
- Where a distribution gives a token no probability, that token's part of a divergence is 0 and, in the mixture, the other distribution's part still counts. Before, the mixture dropped the whole entry and the gradient could be NaN.
