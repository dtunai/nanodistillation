"""`Method`, and the registry that recipes add themselves to."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

from ..objectives import Objective
from ..teachers.views import SameContext


@dataclass
class Method:
    name: str
    teacher: str  # "external": another model; "routed": one of several, chosen per row; "self": the student itself
    view: object = field(default_factory=SameContext)
    objective: Objective = field(default_factory=Objective)
    self_teacher: str | None = None  # "base", "live" or "ema" when teacher == "self"
    teacher_update_rate: float = 0.05
    teacher_sync_steps: int = 1
    needs_reward: bool = False
    success_threshold: float = 1.0
    reprompt_on_own_success: bool = False
    columns: tuple = ("prompt",)
    reference: str = ""
    trl: str | None = None
    notes: str = ""

    def __post_init__(self):
        if self.teacher not in {"external", "routed", "self"}:
            raise ValueError(f"unknown teacher {self.teacher!r}")
        if self.teacher == "self" and self.self_teacher not in {"base", "live", "ema"}:
            raise ValueError("a self-teaching method names its weights: base, live or ema")

    def with_objective(self, **changes) -> Method:
        return replace(self, objective=replace(self.objective, **changes))


_REGISTRY: dict[str, Callable[..., Method]] = {}


def register(name: str):
    def wrap(factory: Callable[..., Method]):
        _REGISTRY[name] = factory
        return factory

    return wrap


def get(name: str, **options) -> Method:
    if name not in _REGISTRY:
        raise KeyError(f"no method {name!r}; registered: {available()}")
    return _REGISTRY[name](**options)


def available() -> list[str]:
    return sorted(_REGISTRY)


def unregister(name: str) -> None:
    """Take a recipe out of the registry, for example one a test or a notebook added."""
    _REGISTRY.pop(name, None)
