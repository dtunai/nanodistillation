"""Methods as recipes.

A method of this family is four choices: who the teacher is, what the teacher is shown, which objective compares the
two at each token, and, for a self-teacher, which weights it uses. Each recipe below names its source and the TRL
trainer that implements the same method, where one exists. A new method is one more function under `@register`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable

from .objectives import Objective
from .views import PrivilegedContext, Reprompt, SameContext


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

    def with_objective(self, **changes) -> "Method":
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


@register("opd")
def opd() -> Method:
    return Method(
        name="opd", teacher="external", objective=Objective(mode="sampled_token"),
        reference="Thinking Machines Lab, On-Policy Distillation, 27 October 2025: reverse KL on the tokens the student sampled, scored by a larger model.",
        trl="nearest: trl.experimental.server_distillation.ServerDistillationTrainer (beta=1.0, loss_top_k=1, reverse_kl_top_1_mode='sampled')",
        notes="Works with any teacher that returns the log-probability of the realized token: local, vLLM or SGLang.",
    )


@register("gkd")
def gkd(alpha: float = 0.5) -> Method:
    return Method(
        name="gkd", teacher="external", objective=Objective(mode="full_logits", alpha=alpha),
        reference="Agarwal and others, On-Policy Distillation of Language Models (generalized knowledge distillation), arXiv 2306.13649: generalized Jensen-Shannon divergence on the student's own samples.",
        trl="trl.DistillationTrainer (beta is alpha here; its default is 1.0, reverse KL)",
        notes="Needs the teacher's full logits, so a teacher in this process.",
    )


@register("opd_topk")
def opd_topk(top_k: int = 8, alpha: float = 0.0, add_tail: bool = True) -> Method:
    return Method(
        name="opd_topk", teacher="external", objective=Objective(mode="teacher_topk", alpha=alpha, top_k=top_k, add_tail=add_tail),
        reference="On-policy distillation from a served teacher, which returns only its top-k tokens.",
        trl="trl.experimental.async_distillation.AsyncDistillationTrainer (beta=0.0, teacher_top_k=8, add_tail_bucket=True are its defaults)",
    )


@register("opd_student_topk")
def opd_student_topk(top_k: int = 16) -> Method:
    return Method(
        name="opd_student_topk", teacher="external", objective=Objective(mode="student_topk", alpha=1.0, top_k=top_k, add_tail=False),
        reference="Li and others, Rethinking On-Policy Distillation, arXiv 2604.13016 (version 3), equation 5: reverse KL on the student's top-k tokens, k=16, with student and teacher both renormalized on them.",
        trl=None,
        notes="Needs a teacher that scores tokens the caller names: one in this process, or SGLang. Miles' --opd-log-prob-top-k uses the same support differently: as a number subtracted from the advantage, without a gradient of its own.",
    )


@register("iw_opd")
def iw_opd(gamma: float = 0.5, epsilon: float = 1e-8) -> Method:
    return Method(
        name="iw_opd", teacher="external", objective=Objective(mode="sampled_token", position_weighting="iw_opd", gamma=gamma, epsilon=epsilon),
        reference="On the Position Bias of On-Policy Distillation, arXiv 2606.22600: weight each token's update by how far teacher and student had drifted before it.",
        trl="trl.experimental.iw_opd.IWOPDTrainer (distillation_objective='iw_opd')",
        notes="The weight formula is the one in TRL 1.20's implementation; the paper itself was not read.",
    )


@register("mopd")
def mopd(advantage_clip: float | None = 5.0) -> Method:
    return Method(
        name="mopd", teacher="routed", objective=Objective(mode="sampled_token", advantage_clip=advantage_clip), columns=("prompt", "teacher_id"),
        reference="Ma and others, MOPD: Multi-Teacher On-Policy Distillation, arXiv 2606.30406: each rollout is scored by its own domain's specialist; the advantage is the teacher-student log-ratio on the sampled token, clipped at 5.",
        trl="trl.DistillationTrainer with a dict of teachers, or trl.experimental.async_distillation.AsyncDistillationTrainer with several teacher_server_urls",
        notes="This is the paper's third stage only: the specialists, each trained by RL from the same checkpoint as the student, must already exist. The paper's other form, on the teacher's top 64 tokens with a correction term, is not here.",
    )


@register("sdft")
def sdft(teacher_kind: str = "base", alpha: float = 0.5, top_k: int = 100, template: str = "{prompt}\n\n{privileged_context}") -> Method:
    return Method(
        name="sdft", teacher="self", self_teacher=teacher_kind, view=PrivilegedContext(template=template),
        objective=Objective(mode="student_topk", alpha=alpha, top_k=top_k, add_tail=False, is_clip=2.0), columns=("prompt", "privileged_context"),
        reference="Shenfeld, Damani, Hübotter, Agrawal, Self-Distillation Enables Continual Learning, arXiv 2601.19897: the model, shown a demonstration, teaches itself on its own samples.",
        trl="trl.experimental.sdft.SDFTTrainer (the defaults here are its defaults)",
        notes="These are TRL's settings. The paper ran something else: see sdft_paper.",
    )


@register("sdft_paper")
def sdft_paper(update_rate: float = 0.05, skip_first: int = 0, template: str = "{prompt}\n\n{privileged_context}") -> Method:
    return Method(
        name="sdft_paper", teacher="self", self_teacher="ema", teacher_update_rate=update_rate, view=PrivilegedContext(template=template),
        objective=Objective(mode="full_logits", alpha=0.0, skip_first=skip_first), columns=("prompt", "privileged_context"),
        reference="The same paper, as its authors say they ran it: a moving average of the student as the teacher (section 3), and per-token forward KL for every reported result (the repository's note of 04/07/26, although equation 1 is the reverse KL).",
        trl="trl.experimental.sdft.SDFTTrainer with teacher_model_kind='ema', distillation_mode='full_logits', distillation_alpha=0.0",
        notes="The paper masks the loss on the first few tokens as a fix for artifacts; it gives no count, so skip_first is 0 until set. Its prompt template for the teacher is not reproduced here.",
    )


@register("opsd")
def opsd(pointwise_clip: float | None = None, template: str = "{prompt}\n\n{privileged_context}") -> Method:
    return Method(
        name="opsd", teacher="self", self_teacher="base", view=PrivilegedContext(template=template),
        objective=Objective(mode="full_logits", alpha=0.0, pointwise_clip=pointwise_clip), columns=("prompt", "privileged_context"),
        reference="Zhao and others, Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models, arXiv 2601.18734 (version 4): the model at its initial weights, shown the problem and a reference solution, scores the student's own rollout; forward KL over the whole vocabulary, each vocabulary entry's term capped.",
        trl=None,
        notes="TRL has no trainer under this name. The paper gives no value for the cap, so it is off until set. The paper trains for about 100 steps and says longer training can collapse.",
    )


@register("sdpo")
def sdpo(teacher_kind: str = "ema", success_threshold: float = 1.0, include_feedback: bool = False) -> Method:
    return Method(
        name="sdpo", teacher="self", self_teacher=teacher_kind, view=Reprompt(feedback_column="privileged_context" if include_feedback else None),
        objective=Objective(mode="sampled_token", is_clip=2.0), needs_reward=True, success_threshold=success_threshold,
        reference="Hübotter and others, Reinforcement Learning via Self-Distillation, arXiv 2601.20802: a successful attempt, and feedback from the environment, are shown to the model, and what it then predicts is distilled back.",
        trl="trl.experimental.sdpo.SDPOTrainer (distillation_weight=1.0, the pure-distillation setting, is what this recipe does)",
        notes="These are TRL's settings, and only the distillation term; TRL's trainer can also mix in a policy-gradient loss on the reward. For the form the paper adopts, see sdpo_paper.",
    )


@register("sdpo_paper")
def sdpo_paper(top_k: int = 100, success_threshold: float = 1.0, include_feedback: bool = True) -> Method:
    return Method(
        name="sdpo_paper", teacher="self", self_teacher="ema", view=Reprompt(feedback_column="privileged_context" if include_feedback else None),
        objective=Objective(mode="student_topk", alpha=0.5, top_k=top_k, add_tail=True), needs_reward=True, success_threshold=success_threshold,
        reference="The same paper, as it describes its loss: the symmetric Jensen-Shannon divergence on the top K logits plus a tail term, K=100 given as an example, with a regularised self-teacher.",
        trl="trl.experimental.sdpo.SDPOTrainer with distillation_mode='topk_logits', distillation_topk=100, distillation_alpha=0.5, distillation_add_tail=True",
        notes="That the top K is the student's comes from a summary of the paper's appendix, not from its text as read. In the paper the teacher is the current policy shown the feedback, regularised by a moving average or by interpolation with the initial teacher; here it is the moving average.",
    )
