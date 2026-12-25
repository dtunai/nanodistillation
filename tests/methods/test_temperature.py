"""An objective's temperature reaches the student and the teacher once each, wherever the teacher runs."""

import pytest
import torch

import nanodistillation as nd
from conftest import EOS, PAD, make_model
from nanodistillation import distill_step
from nanodistillation.backends import LocalModel, SGLangServer, VLLMServer
from nanodistillation.backends.local import completion_logits
from nanodistillation.objectives import divergence, support_divergence
from nanodistillation.testing import FakeServer

ROWS = [{"prompt": "w5 w9 w11"}, {"prompt": "w30 w31 w32 w33"}, {"prompt": "w7 w8"}]


@pytest.fixture()
def fixed(tokenizer):
    """A student and a teacher without dropout, and samples drawn once, so that every loss can be redone by hand."""
    student, teacher = make_model(0).eval(), make_model(1).eval()
    torch.manual_seed(0)
    prompts = [nd.encode_prompt(tokenizer, row["prompt"]) for row in ROWS]
    rollouts = LocalModel(student, PAD, EOS).sample(prompts, max_new_tokens=5)
    with torch.no_grad():
        s, targets, mask = completion_logits(student, prompts, rollouts.completion_ids, PAD)
        t, _, _ = completion_logits(teacher, prompts, rollouts.completion_ids, PAD)
    return student, teacher, rollouts, s, t, targets, mask


def by_hand(name, s, t, targets, mask, tau):
    """The recipe's loss from the two models' logits, with the temperature written out."""
    slp, tlp = torch.log_softmax(s / tau, -1), torch.log_softmax(t / tau, -1)
    if name == "opd":
        own, theirs = (lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1) for lp in (slp, tlp))
        per_token = -own * (theirs - own)
    elif name == "gkd":
        per_token = divergence(slp, tlp, 0.5)
    elif name == "opd_topk":
        ids = torch.topk(t, 8, dim=-1).indices
        per_token = support_divergence(slp.gather(-1, ids), tlp.gather(-1, ids), True, 0.0)
    else:
        ids = torch.topk(s, 8, dim=-1).indices
        per_token = support_divergence(slp.gather(-1, ids), tlp.gather(-1, ids), False, 1.0)
    return (per_token * mask).sum() / mask.sum()


@pytest.mark.parametrize("tau", [1.0, 2.0, 0.5])
@pytest.mark.parametrize("name", ["opd", "gkd", "opd_topk", "opd_student_topk"])
def test_a_local_teacher_is_read_at_the_objectives_temperature(name, tau, fixed, tokenizer):
    student, teacher, rollouts, s, t, targets, mask = fixed
    options = {"top_k": 8} if "topk" in name else {}
    method = nd.get(name, **options).with_objective(temperature=tau)
    loss, _ = distill_step(student, tokenizer, ROWS, method, teacher=LocalModel(teacher, PAD, EOS), rollouts=rollouts)
    assert torch.allclose(loss, by_hand(name, s, t, targets, mask, tau), rtol=1e-4, atol=1e-6)


def test_a_self_teacher_is_read_at_the_objectives_temperature(fixed, tokenizer):
    """SDFT's objective works on the student's top tokens with a teacher in this process: the case in which the
    teacher's logits used to be divided by the temperature twice."""
    student, _, rollouts, s, _, targets, mask = fixed
    rows = [{**row, "privileged_context": "w20 w21"} for row in ROWS]
    method = nd.get("sdft", teacher_kind="live", top_k=8).with_objective(temperature=2.0, is_clip=None)
    teacher = nd.SelfTeacher(student, PAD, EOS, kind="live")
    loss, _ = distill_step(student, tokenizer, rows, method, teacher=teacher, rollouts=rollouts)
    shown = [nd.encode_prompt(tokenizer, method.view.teacher_prompt(row)) for row in rows]
    with torch.no_grad():
        t, _, _ = completion_logits(student, shown, rollouts.completion_ids, PAD)
    ids = torch.topk(s, 8, dim=-1).indices
    slp, tlp = torch.log_softmax(s / 2.0, -1).gather(-1, ids), torch.log_softmax(t / 2.0, -1).gather(-1, ids)
    want = (support_divergence(slp, tlp, False, 0.5) * mask).sum() / mask.sum()
    assert torch.allclose(loss, want, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("flavour", ["vllm", "sglang"])
def test_a_served_teacher_refuses_a_temperature_it_cannot_apply(flavour, fixed, tokenizer):
    """Both servers score prompt positions at temperature 1 whatever the request says. Asking for another one must
    fail, not return numbers at temperature 1 under another name."""
    student, teacher, rollouts, *_ = fixed
    with FakeServer(teacher, PAD, EOS) as server:
        served = VLLMServer(server.base_url) if flavour == "vllm" else SGLangServer(server.base_url)
        with pytest.raises(NotImplementedError, match="temperature 1"):
            distill_step(
                student,
                tokenizer,
                ROWS,
                nd.get("opd").with_objective(temperature=2.0),
                teacher=served,
                rollouts=rollouts,
            )
        loss, _ = distill_step(student, tokenizer, ROWS, nd.get("opd"), teacher=served, rollouts=rollouts)
        assert torch.isfinite(loss)
