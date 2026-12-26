"""Recipes in which the student teaches itself: the teacher is the same model, shown more than the student sees."""

from __future__ import annotations

from ..objectives import Objective
from ..teachers.views import PrivilegedContext, Reprompt
from .registry import Method, register


@register("sdft")
def sdft(
    teacher_kind: str = "base", alpha: float = 0.5, top_k: int = 100, template: str = "{prompt}\n\n{privileged_context}"
) -> Method:
    return Method(
        name="sdft",
        teacher="self",
        self_teacher=teacher_kind,
        view=PrivilegedContext(template=template),
        objective=Objective(mode="student_topk", alpha=alpha, top_k=top_k, add_tail=False, is_clip=2.0),
        columns=("prompt", "privileged_context"),
        reference="Shenfeld, Damani, Hübotter, Agrawal, Self-Distillation Enables Continual Learning, arXiv 2601.19897: the model, shown a demonstration, teaches itself on its own samples.",
        trl="trl.experimental.sdft.SDFTTrainer (the defaults here are its defaults)",
        notes="These are TRL's settings. The paper ran something else: see sdft_paper.",
    )


@register("sdft_paper")
def sdft_paper(
    update_rate: float = 0.05, skip_first: int = 0, template: str = "{prompt}\n\n{privileged_context}"
) -> Method:
    return Method(
        name="sdft_paper",
        teacher="self",
        self_teacher="ema",
        teacher_update_rate=update_rate,
        view=PrivilegedContext(template=template),
        objective=Objective(mode="full_logits", alpha=0.0, skip_first=skip_first),
        columns=("prompt", "privileged_context"),
        reference="The same paper, as its authors say they ran it: a moving average of the student as the teacher (section 3), and per-token forward KL for every reported result (the repository's note of 04/07/26, although equation 1 is the reverse KL).",
        trl="trl.experimental.sdft.SDFTTrainer with teacher_model_kind='ema', distillation_mode='full_logits', distillation_alpha=0.0",
        notes="The paper masks the loss on the first few tokens as a fix for artifacts; it gives no count, so skip_first is 0 until set. Its prompt template for the teacher is not reproduced here.",
    )


@register("opsd")
def opsd(
    pointwise_clip: float | None = None,
    teacher_kind: str = "base",
    template: str = "{prompt}\n\n{privileged_context}",
) -> Method:
    return Method(
        name="opsd",
        teacher="self",
        self_teacher=teacher_kind,
        view=PrivilegedContext(template=template),
        objective=Objective(mode="full_logits", alpha=0.0, pointwise_clip=pointwise_clip),
        columns=("prompt", "privileged_context"),
        reference="Zhao and others, Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models, arXiv 2601.18734 (version 4): the model at its initial weights (or shared live weights), shown the problem and a reference solution, scores the student's own rollout; forward KL over the whole vocabulary, each vocabulary entry's term capped.",
        trl=None,
        notes="TRL has no trainer under this name. The paper gives no value for the cap, so it is off until set. The paper trains for about 100 steps and says longer training can collapse.",
    )


@register("sdpo")
def sdpo(teacher_kind: str = "ema", success_threshold: float = 1.0, include_feedback: bool = False) -> Method:
    return Method(
        name="sdpo",
        teacher="self",
        self_teacher=teacher_kind,
        view=Reprompt(feedback_column="privileged_context" if include_feedback else None),
        objective=Objective(mode="sampled_token", is_clip=2.0),
        needs_reward=True,
        success_threshold=success_threshold,
        reference="Hübotter and others, Reinforcement Learning via Self-Distillation, arXiv 2601.20802: a successful attempt, and feedback from the environment, are shown to the model, and what it then predicts is distilled back.",
        trl="trl.experimental.sdpo.SDPOTrainer (distillation_weight=1.0, the pure-distillation setting, is what this recipe does)",
        notes="These are TRL's settings, and only the distillation term; TRL's trainer can also mix in a policy-gradient loss on the reward. For the form the paper adopts, see sdpo_paper.",
    )


@register("sdpo_paper")
def sdpo_paper(top_k: int = 100, success_threshold: float = 1.0, include_feedback: bool = True) -> Method:
    return Method(
        name="sdpo_paper",
        teacher="self",
        self_teacher="ema",
        view=Reprompt(feedback_column="privileged_context" if include_feedback else None),
        objective=Objective(mode="student_topk", alpha=0.5, top_k=top_k, add_tail=True),
        needs_reward=True,
        success_threshold=success_threshold,
        reference="The same paper, as it describes its loss: the symmetric Jensen-Shannon divergence on the top K logits plus a tail term, K=100 given as an example, with a regularised self-teacher.",
        trl="trl.experimental.sdpo.SDPOTrainer with distillation_mode='topk_logits', distillation_topk=100, distillation_alpha=0.5, distillation_add_tail=True",
        notes="That the top K is the student's comes from a summary of the paper's appendix, not from its text as read. In the paper the teacher is the current policy shown the feedback, regularised by a moving average or by interpolation with the initial teacher; here it is the moving average.",
    )
