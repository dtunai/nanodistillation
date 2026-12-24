"""Where the teacher's weights come from when the model teaches itself, and how several teachers share one batch.

`views` says what a teacher is shown, `self_teacher` where a self-teacher's weights come from, `router` how several
teachers share a batch.
"""

from .router import Router, merge_signals
from .self_teacher import SelfTeacher
from .views import PrivilegedContext, Reprompt, SameContext, is_conversational

__all__ = [
    "PrivilegedContext",
    "Reprompt",
    "Router",
    "SameContext",
    "SelfTeacher",
    "is_conversational",
    "merge_signals",
]
