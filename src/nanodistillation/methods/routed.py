"""Recipes with several teachers, one per row."""

from __future__ import annotations

from ..objectives import Objective
from .registry import Method, register


@register("mopd")
def mopd(advantage_clip: float | None = 5.0) -> Method:
    return Method(
        name="mopd",
        teacher="routed",
        objective=Objective(mode="sampled_token", advantage_clip=advantage_clip),
        columns=("prompt", "teacher_id"),
        reference="Ma and others, MOPD: Multi-Teacher On-Policy Distillation, arXiv 2606.30406: each rollout is scored by its own domain's specialist; the advantage is the teacher-student log-ratio on the sampled token, clipped at 5.",
        trl="trl.DistillationTrainer with a dict of teachers, or trl.experimental.async_distillation.AsyncDistillationTrainer with several teacher_server_urls",
        notes="This is the paper's third stage only: the specialists, each trained by RL from the same checkpoint as the student, must already exist. The paper's other form, on the teacher's top 64 tokens with a correction term, is not here.",
    )
