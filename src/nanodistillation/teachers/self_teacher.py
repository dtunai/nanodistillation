"""The student as its own teacher: at its starting weights, at its current weights, or as a moving average."""

from __future__ import annotations

import copy

import torch

from ..backends.local import LocalModel
from ..signals import TeacherSignal


class SelfTeacher:
    """The student as its own teacher.

    kind "base": the weights the student started with, frozen. "live": the student as it is now. "ema": a moving
    average, `teacher <- (1 - rate) * teacher + rate * student`, updated every `sync_steps` optimizer steps.

    "base" and "ema" hold a second copy of the model in memory. For adapters, where the base is the model with the
    adapter switched off, TRL's own SDFT and SDPO trainers do this without a copy.
    """

    def __init__(
        self,
        student,
        pad_token_id: int,
        eos_token_id=None,
        kind: str = "base",
        update_rate: float = 0.05,
        sync_steps: int = 1,
    ):
        if kind not in {"base", "live", "ema"}:
            raise ValueError(f"unknown self-teacher kind {kind!r}")
        self.kind, self.update_rate, self.sync_steps = kind, update_rate, sync_steps
        self.model = student if kind == "live" else copy.deepcopy(student).requires_grad_(False)
        self.scorer = LocalModel(self.model, pad_token_id, eos_token_id)
        self.capabilities = self.scorer.capabilities

    def score(self, *args, **kwargs) -> TeacherSignal:
        return self.scorer.score(*args, **kwargs)

    @torch.no_grad()
    def step(self, student, global_step: int) -> bool:
        """Call after an optimizer step. Returns True when the teacher's weights moved."""
        if self.kind != "ema" or global_step % max(self.sync_steps, 1) != 0:
            return False
        for teacher_param, student_param in zip(self.model.parameters(), student.parameters(), strict=True):
            teacher_param.lerp_(student_param.detach().to(teacher_param.device), self.update_rate)
        return True
