"""Recipes whose teacher is another model, shown the same prompt as the student."""

from __future__ import annotations

from ..objectives import Objective
from .registry import Method, register


@register("opd")
def opd() -> Method:
    return Method(
        name="opd",
        teacher="external",
        objective=Objective(mode="sampled_token"),
        reference="Thinking Machines Lab, On-Policy Distillation, 27 October 2025: reverse KL on the tokens the student sampled, scored by a larger model.",
        trl="nearest: trl.experimental.server_distillation.ServerDistillationTrainer (beta=1.0, loss_top_k=1, reverse_kl_top_1_mode='sampled')",
        notes="Works with any teacher that returns the log-probability of the realized token: local, vLLM or SGLang.",
    )


@register("gkd")
def gkd(alpha: float = 0.5) -> Method:
    return Method(
        name="gkd",
        teacher="external",
        objective=Objective(mode="full_logits", alpha=alpha),
        reference="Agarwal and others, On-Policy Distillation of Language Models (generalized knowledge distillation), arXiv 2306.13649: generalized Jensen-Shannon divergence on the student's own samples.",
        trl="trl.DistillationTrainer (beta is alpha here; its default is 1.0, reverse KL)",
        notes="Needs the teacher's full logits, so a teacher in this process.",
    )


@register("opd_topk")
def opd_topk(top_k: int = 8, alpha: float = 0.0, add_tail: bool = True) -> Method:
    return Method(
        name="opd_topk",
        teacher="external",
        objective=Objective(mode="teacher_topk", alpha=alpha, top_k=top_k, add_tail=add_tail),
        reference="On-policy distillation from a served teacher, which returns only its top-k tokens.",
        trl="trl.experimental.async_distillation.AsyncDistillationTrainer (beta=0.0, teacher_top_k=8, add_tail_bucket=True are its defaults)",
    )


@register("opd_student_topk")
def opd_student_topk(top_k: int = 16) -> Method:
    return Method(
        name="opd_student_topk",
        teacher="external",
        objective=Objective(mode="student_topk", alpha=1.0, top_k=top_k, add_tail=False),
        reference="Li and others, Rethinking On-Policy Distillation, arXiv 2604.13016 (version 3), equation 5: reverse KL on the student's top-k tokens, k=16, with student and teacher both renormalized on them.",
        trl=None,
        notes="Needs a teacher that scores tokens the caller names: one in this process, or SGLang. Miles' --opd-log-prob-top-k uses the same support differently: as a number subtracted from the advantage, without a gradient of its own.",
    )


@register("iw_opd")
def iw_opd(gamma: float = 0.5, epsilon: float = 1e-8) -> Method:
    return Method(
        name="iw_opd",
        teacher="external",
        objective=Objective(mode="sampled_token", position_weighting="iw_opd", gamma=gamma, epsilon=epsilon),
        reference="On the Position Bias of On-Policy Distillation, arXiv 2606.22600: weight each token's update by how far teacher and student had drifted before it.",
        trl="trl.experimental.iw_opd.IWOPDTrainer (distillation_objective='iw_opd')",
        notes="The weight formula is the one in TRL 1.20's implementation.",
    )
