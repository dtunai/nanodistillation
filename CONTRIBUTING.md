# Contributing

## Set up

```
git clone https://github.com/dtunai/nanodistillation
cd nanodistillation
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]" ruff==0.17.8
```

## Before a pull request

```
.venv/bin/python -m pytest -q                                  # the suite
NANODISTILLATION_KERNELS=off .venv/bin/python -m pytest -q     # the same, with PyTorch in place of the kernels
.venv/bin/ruff check . && .venv/bin/ruff format .              # lint and format
```

CI runs the same on Python 3.11, 3.12 and 3.13 and builds the package. On a machine with an NVIDIA GPU and
`cuda-core`, also run `.venv/bin/python -m pytest -m cuda`.

## Where things go

[docs/layout.md](docs/layout.md) is the map of the source. In short:

- **A new method** is one function under `@register` in `src/nanodistillation/methods/`, in the module for its kind
  of teacher: `external.py`, `routed.py` or `self_distillation.py`. Name its source in `reference`, say in `notes`
  what it leaves out, add a row to [docs/methods.md](docs/methods.md), and a test in `tests/methods/` that runs a step.
- **A new loss or estimator** goes in `src/nanodistillation/objectives/` and gets a mode of `Objective`.
- **A new backend** implements `Sampler` and `Scorer` from `backends/protocols.py`, states its `capabilities`, and is
  tested against `nanodistillation.testing.FakeServer` or a fake of its own.
- **A kernel** is written once in `kernels/nd_kernels.h` as phases over a row, so that the C and the CUDA build share
  it, and is held to the PyTorch reference in `tests/kernels/`.
- Tests mirror the packages: `tests/<package>/`.

## Style

- Line length 120, formatted and linted by Ruff as configured in `pyproject.toml`.
- A docstring says what a thing is for and what it assumes, in plain sentences.
- A recipe or a comment names its source: the paper, the page, the file of another library.

## Versions

The version is the git tag. See [RELEASING.md](RELEASING.md), and add a line to [CHANGELOG.md](CHANGELOG.md) under
"Unreleased" with every change a user would notice.
