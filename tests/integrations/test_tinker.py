"""A student trained on Tinker gets the loss and the gradient that `distill_step` gives a student in this process.

Run against `nanodistillation.testing.fake_tinker`, which stands in for the Tinker SDK.
"""

import copy

import pytest
import torch

import nanodistillation as nd
from conftest import EOS, PAD, make_model
from nanodistillation import distill_step
from nanodistillation.backends import LocalModel, TinkerModel
from nanodistillation.integrations.tinker import TinkerStudent
from nanodistillation.testing import fake_tinker

ROWS = [
    {"prompt": "w5 w9 w11", "privileged_context": "w20 w21", "teacher_id": "math"},
    {"prompt": [{"role": "user", "content": "w7 w8"}], "privileged_context": "w22", "teacher_id": "code"},
    {"prompt": "w30 w31 w32 w33", "privileged_context": "w23 w24 w25", "teacher_id": "math"},
]


def on_tinker(model, tokenizer, **options):
    """A student on the stand-in service whose sampler reports the model's own log-probabilities and top tokens."""
    training = fake_tinker.TrainingClient(model, tokenizer, PAD, EOS, tempered_sample_logprobs=False)
    return TinkerStudent(training, sdk=fake_tinker, sample_top_k=8, raw_sample_logprobs=True, **options)


def gradients(model):
    return [None if p.grad is None else p.grad.clone() for p in model.parameters()]


def same(a, b):
    return all(
        (x is None and y is None) or torch.allclose(x, y, rtol=2e-3, atol=1e-6) for x, y in zip(a, b, strict=True)
    )


def reward_first_two(rows, texts):
    return [1.0, 1.0, 0.0, 0.0, 1.0, 0.0][: len(texts)]


CASES = {
    "opd": ("importance_sampling", {}),
    "iw_opd": ("importance_sampling", {}),
    "mopd": ("importance_sampling", {}),
    "opd_topk": ("custom", {}),
    "opd_student_topk": ("custom", {"top_k": 8}),
    "sdft": ("custom", {"top_k": 8}),
    "sdpo": ("custom", {"teacher_kind": "base"}),
    "sdpo_paper": ("custom", {"top_k": 8}),
}


@pytest.mark.parametrize("teacher_where", ["local", "tinker"])
@pytest.mark.parametrize("name", sorted(CASES))
def test_a_step_on_tinker_is_the_step_in_this_process(name, teacher_where, tokenizer):
    call, options = CASES[name]
    method = nd.get(name, **options)
    student, teacher, other = make_model(0).eval(), make_model(1).eval(), make_model(2).eval()
    remote = copy.deepcopy(student)
    where = lambda model: (
        LocalModel(model, PAD, EOS)
        if teacher_where == "local"
        else TinkerModel(fake_tinker.SamplingClient(model, None, PAD, EOS), sdk=fake_tinker)
    )
    scorer = {"math": where(teacher), "code": where(other)} if name == "mopd" else where(teacher)
    generations = 2 if method.needs_reward else 1
    rows = [row for row in ROWS for _ in range(generations)]
    learner = on_tinker(remote, tokenizer)
    torch.manual_seed(0)
    prompts = [nd.encode_prompt(tokenizer, row["prompt"]) for row in rows]
    rollouts = learner.sampler.sample(prompts, max_new_tokens=5, stop_token_ids=[EOS])
    shared = dict(teacher=scorer, rollouts=rollouts, num_generations=generations)
    if method.needs_reward:
        shared["reward_fn"] = reward_first_two

    loss, here = distill_step(student, tokenizer, ROWS, method, **shared)
    loss.backward()
    there = learner.distill_step(tokenizer, ROWS, method, **shared)

    assert there["training_call"] == call
    assert there["loss"] == pytest.approx(float(loss), rel=1e-3, abs=1e-6)
    assert there["distilled_fraction"] == here["distilled_fraction"] and there["teacher_missing"] == 0.0
    assert there["teacher_logprob"] == pytest.approx(here["teacher_logprob"], rel=1e-4)
    assert same(gradients(remote), gradients(student))
    assert any(g is not None and bool(g.abs().sum() > 0) for g in gradients(remote))


def test_the_custom_call_and_the_builtin_call_give_one_gradient(tokenizer):
    student, teacher = make_model(0).eval(), make_model(1).eval()
    a, b = copy.deepcopy(student), copy.deepcopy(student)
    torch.manual_seed(0)
    first = on_tinker(a, tokenizer)
    prompts = [nd.encode_prompt(tokenizer, row["prompt"]) for row in ROWS]
    rollouts = first.sampler.sample(prompts, max_new_tokens=5, stop_token_ids=[EOS])
    scorer = LocalModel(teacher, PAD, EOS)
    builtin = first.distill_step(tokenizer, ROWS, nd.get("opd"), teacher=scorer, rollouts=rollouts, loss="builtin")
    custom = on_tinker(b, tokenizer).distill_step(
        tokenizer, ROWS, nd.get("opd"), teacher=scorer, rollouts=rollouts, loss="custom"
    )
    assert (builtin["training_call"], custom["training_call"]) == ("importance_sampling", "custom")
    assert builtin["loss"] == pytest.approx(custom["loss"], rel=1e-4) and same(gradients(a), gradients(b))
    assert builtin["tinker/loss:sum"] != 0.0 and "tinker/nanodistillation/loss" in custom


def test_tempered_samples_go_through_the_custom_call(tokenizer):
    """When the recorded log-probabilities are not the model's own, they cannot be the built-in loss's
    `logprobs`: the student's own, from the service's forward pass, are used instead."""
    student, teacher = make_model(0).eval(), make_model(1).eval()
    training = fake_tinker.TrainingClient(student, tokenizer, PAD, EOS)  # reports them after the temperature
    learner = TinkerStudent(training, sdk=fake_tinker)
    torch.manual_seed(0)
    scorer = LocalModel(teacher, PAD, EOS)
    metrics = learner.distill_step(
        tokenizer, ROWS, nd.get("opd"), teacher=scorer, temperature=0.7, max_completion_length=5
    )
    assert metrics["training_call"] == "custom" and training.calls[-1] == "forward_backward_custom"
    with pytest.raises(ValueError, match="use loss='custom'"):
        learner.distill_step(tokenizer, ROWS, nd.get("opd"), teacher=scorer, temperature=0.7, loss="builtin")
    plain = learner.distill_step(tokenizer, ROWS, nd.get("opd"), teacher=scorer, max_completion_length=5)
    assert plain["training_call"] == "importance_sampling"  # at temperature 1 the two are the same number


def test_what_cannot_be_trained_on_tinker_is_said(tokenizer):
    learner = on_tinker(make_model(0).eval(), tokenizer)
    scorer = LocalModel(make_model(1).eval(), PAD, EOS)
    for name in ("gkd", "opsd", "sdft_paper"):
        with pytest.raises(NotImplementedError, match="no full logits"):
            learner.distill_step(tokenizer, ROWS, nd.get(name), teacher=scorer)
    with pytest.raises(NotImplementedError, match="temperature 1"):
        learner.distill_step(tokenizer, ROWS, nd.get("opd").with_objective(temperature=2.0), teacher=scorer)
    without_tops = TinkerStudent(fake_tinker.TrainingClient(make_model(0).eval(), tokenizer, PAD, EOS), sdk=fake_tinker)
    served = TinkerModel(fake_tinker.SamplingClient(make_model(1).eval(), None, PAD, EOS), sdk=fake_tinker)
    with pytest.raises(NotImplementedError, match="sample_top_k=16"):
        without_tops.distill_step(tokenizer, ROWS, nd.get("opd_student_topk"), teacher=served)


def test_a_student_on_tinker_samples_from_its_new_weights_after_a_step(tokenizer):
    model = make_model(0).eval()
    learner = on_tinker(model, tokenizer)
    scorer = LocalModel(make_model(1).eval(), PAD, EOS)
    before = [p.detach().clone() for p in model.parameters()]
    first = learner.sampler
    torch.manual_seed(0)
    learner.distill_step(tokenizer, ROWS, nd.get("opd"), teacher=scorer, max_completion_length=5)
    assert learner.sampler is first  # gradients alone change no weights
    assert all(torch.equal(p, q) for p, q in zip(model.parameters(), before, strict=True))
    learner.distill_step(tokenizer, ROWS, nd.get("opd"), teacher=scorer, max_completion_length=5, learning_rate=1e-2)
    assert learner.training.calls[-2:] == ["forward_backward:importance_sampling", "optim_step"] or (
        "optim_step" in learner.training.calls[-3:]
    )
    assert any(not torch.equal(p, q) for p, q in zip(model.parameters(), before, strict=True))
    second = learner.sampler
    assert second is not first
    old, new = next(first.client.model.parameters()), next(second.client.model.parameters())
    assert not torch.equal(old, new) and torch.equal(new, next(model.parameters()))


def test_a_student_on_tinker_moves_towards_its_teacher(tokenizer):
    torch.manual_seed(0)
    model, teacher = make_model(0).eval(), make_model(1).eval()
    learner = on_tinker(model, tokenizer)
    scorer = LocalModel(teacher, PAD, EOS)
    rows = [{"prompt": "w5 w9 w11"}, {"prompt": "w7 w8"}, {"prompt": "w30 w31"}, {"prompt": "w12 w13 w14"}]
    gaps = []
    for _ in range(40):
        metrics = learner.distill_step(
            tokenizer, rows, nd.get("opd_topk", top_k=16), teacher=scorer, max_completion_length=6, learning_rate=3e-3
        )
        gaps.append(metrics["loss"])
    assert sum(gaps[-8:]) / 8 < 0.5 * sum(gaps[:8]) / 8, (gaps[:3], gaps[-3:])
