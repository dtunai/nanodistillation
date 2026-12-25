"""nanodistillation: a training framework for on-policy distillation and self-distillation of language models.

One step, many methods: the student samples, a teacher scores the samples token by token, an objective compares the
two. The teacher can be another model, one of several, or the student itself shown more than the student sees; it can
run in this process, behind vLLM or behind SGLang.
"""

from . import methods
from .methods import Method, available, get, register, unregister
from .objectives import Objective
from .signals import TeacherSignal
from .step import distill_step, encode_prompt
from .sync import WeightSync, sync_weights
from .teachers import PrivilegedContext, Reprompt, Router, SameContext, SelfTeacher

try:
    from ._version import __version__  # written when the package is built or installed; the version is the git tag
except ImportError:  # a source tree that was never built
    __version__ = "0+unknown"
__all__ = [
    "Method",
    "Objective",
    "PrivilegedContext",
    "Reprompt",
    "Router",
    "SameContext",
    "SelfTeacher",
    "TeacherSignal",
    "WeightSync",
    "available",
    "distill_step",
    "encode_prompt",
    "get",
    "methods",
    "register",
    "sync_weights",
    "unregister",
    "__version__",
]


def __getattr__(name):
    if name == "NanoDistillationTrainer":  # imported on demand, so that the core does not need transformers' Trainer
        from .training import NanoDistillationTrainer

        return NanoDistillationTrainer
    raise AttributeError(name)
