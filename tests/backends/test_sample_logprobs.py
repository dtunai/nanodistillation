"""What kind of log-probability a sampler reports, and what the step does with it."""

import pytest
import torch

import nanodistillation as nd
from conftest import EOS, PAD, make_model
from nanodistillation import distill_step
from nanodistillation.backends import LocalModel, Rollouts, SGLangServer, VLLMServer
from nanodistillation.step import comparable_rollout_logprobs
from nanodistillation.testing import FakeServer

ROWS = [{"prompt": "w5 w9 w11"}, {"prompt": "w30 w31 w32 w33"}]


def scored(model, rollouts, temperature):
    """The model's log-probability of each sampled token at a temperature, from a scoring pass."""
    signal = LocalModel(model, PAD, EOS).score(rollouts.prompt_ids, rollouts.completion_ids, temperature=temperature)
    return [signal.actual_logprobs[b, : len(c)].tolist() for b, c in enumerate(rollouts.completion_ids)]


def near(a, b):
    return all(x == pytest.approx(y, abs=1e-4) for row, other in zip(a, b) for x, y in zip(row, other))


def test_a_local_sampler_says_which_logprobs_it_reports(prompts):
    model = make_model(0).eval()
    torch.manual_seed(0)
    raw = LocalModel(model, PAD, EOS).sample(prompts, max_new_tokens=5, temperature=0.5)
    assert raw.logprobs_are_raw and near(raw.logprobs, scored(model, raw, 1.0))
    torch.manual_seed(0)
    processed = LocalModel(model, PAD, EOS, sample_logprobs="processed").sample(
        prompts, max_new_tokens=5, temperature=0.5
    )
    assert not processed.logprobs_are_raw and near(processed.logprobs, scored(model, processed, 0.5))


def test_local_sampling_keeps_one_tensor_per_step_not_two(prompts, monkeypatch):
    model, seen = make_model(0).eval(), {}
    generate = model.generate

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return generate(*args, **kwargs)

    monkeypatch.setattr(model, "generate", spy)
    LocalModel(model, PAD, EOS).sample(prompts, max_new_tokens=3)
    assert seen["output_logits"] and not seen["output_scores"]
    LocalModel(model, PAD, EOS, sample_logprobs="processed").sample(prompts, max_new_tokens=3)
    assert seen["output_scores"] and not seen["output_logits"]


def test_sglang_reports_logprobs_after_the_temperature_unless_told_otherwise(prompts):
    model = make_model(0).eval()
    with FakeServer(model, PAD, EOS) as server:
        torch.manual_seed(0)
        tempered = SGLangServer(server.base_url).sample(prompts, max_new_tokens=5, temperature=0.5)
    assert not tempered.logprobs_are_raw and near(tempered.logprobs, scored(model, tempered, 0.5))
    with FakeServer(model, PAD, EOS, sglang_original_logprobs=True) as server:
        torch.manual_seed(0)
        original = SGLangServer(server.base_url, original_logprobs=True).sample(
            prompts, max_new_tokens=5, temperature=0.5
        )
    assert original.logprobs_are_raw and near(original.logprobs, scored(model, original, 1.0))


def test_vllm_reports_the_models_own_logprobs_by_default(prompts):
    model = make_model(0).eval()
    with FakeServer(model, PAD, EOS) as server:
        torch.manual_seed(0)
        raw = VLLMServer(server.base_url).sample(prompts, max_new_tokens=5, temperature=0.5)
    assert raw.logprobs_are_raw and near(raw.logprobs, scored(model, raw, 1.0))
    with FakeServer(model, PAD, EOS, vllm_logprobs_mode="processed_logprobs") as server:
        torch.manual_seed(0)
        client = VLLMServer(server.base_url, logprobs_mode="processed_logprobs")
        processed = client.sample(prompts, max_new_tokens=5, temperature=0.5)
    assert not processed.logprobs_are_raw and near(processed.logprobs, scored(model, processed, 0.5))
    with pytest.raises(ValueError, match="logprobs_mode"):
        VLLMServer("http://127.0.0.1:1", logprobs_mode="raw_logits")


def test_when_recorded_logprobs_can_be_compared():
    samples = lambda raw: Rollouts([[2]], [[5]], [[-1.0]], logprobs_are_raw=raw)
    assert comparable_rollout_logprobs(samples(True), 1.0, 0.5, 0.9, 20)  # the model's own: always comparable
    assert comparable_rollout_logprobs(samples(False), 1.0, 1.0, 1.0, 0)  # plain sampling: the same number
    assert not comparable_rollout_logprobs(samples(False), 1.0, 0.5, 1.0, 0)  # tempered
    assert not comparable_rollout_logprobs(samples(False), 1.0, 1.0, 0.9, 0)  # top-p
    assert not comparable_rollout_logprobs(samples(False), 1.0, 1.0, 1.0, 20)  # top-k
    assert not comparable_rollout_logprobs(samples(True), 2.0, 1.0, 1.0, 0)  # the objective is not at temperature 1
    assert not comparable_rollout_logprobs(Rollouts([[2]], [[5]], None), 1.0, 1.0, 1.0, 0)


def test_tempered_sample_logprobs_stay_out_of_the_loss(tokenizer):
    """IW-OPD reads the recorded log-probabilities as the student's own. Tempered ones are not, so the step must
    leave them out and fall back on the student's log-probabilities from its own forward pass."""
    student, teacher = make_model(0).eval(), make_model(1).eval()
    scorer, method = LocalModel(teacher, PAD, EOS), nd.get("iw_opd")
    with FakeServer(student, PAD, EOS) as server:
        torch.manual_seed(0)
        prompts = [nd.encode_prompt(tokenizer, row["prompt"]) for row in ROWS]
        drawn = SGLangServer(server.base_url).sample(prompts, max_new_tokens=6, temperature=0.5)
    step = lambda rollouts: distill_step(
        student, tokenizer, ROWS, method, teacher=scorer, rollouts=rollouts, temperature=0.5
    )[0]
    without = step(Rollouts(drawn.prompt_ids, drawn.completion_ids, None))
    mislabelled = step(Rollouts(drawn.prompt_ids, drawn.completion_ids, drawn.logprobs, logprobs_are_raw=True))
    assert torch.allclose(step(drawn), without, rtol=1e-5)
    assert not torch.allclose(mislabelled, without, rtol=1e-3)
