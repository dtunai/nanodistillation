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
