"""Methods as recipes.

A method of this family is four choices: who the teacher is, what the teacher is shown, which objective compares the
two at each token, and, for a self-teacher, which weights it uses. Each recipe below names its source and the TRL
trainer that implements the same method, where one exists. A new method is one more function under `@register`.

`registry` holds `Method` and the registry. The recipes are grouped by who the teacher is: `external` (another
model), `routed` (one of several) and `self_distillation` (the student itself). Importing a module registers its
recipes.
"""

from . import external, routed, self_distillation  # noqa: F401  (imported for their recipes)
from .registry import Method, available, get, register, unregister

__all__ = ["Method", "available", "get", "register", "unregister"]
