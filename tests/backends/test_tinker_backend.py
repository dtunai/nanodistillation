"""The Tinker backend, run against the stand-in for the Tinker SDK in `nanodistillation.testing.fake_tinker`."""

import sys

import pytest
import torch

from conftest import EOS, PAD, make_model
from nanodistillation.backends import LocalModel, TinkerModel, check_tokenizer
from nanodistillation.testing import fake_tinker


@pytest.fixture()
def model():
    return make_model(1).eval()


def client(model, tokenizer=None, **options):
    return fake_tinker.SamplingClient(model, tokenizer, PAD, EOS, **options)


def test_a_teacher_on_tinker_scores_what_a_local_teacher_scores(model, prompts):
    completions = [[12, 13, 14], [20], [5, 6, 7, 8, 9]]
    local, served = LocalModel(model, PAD, EOS), TinkerModel(client(model), sdk=fake_tinker)
    plain = served.score(prompts, completions)
    want = local.score(prompts, completions)
    assert torch.equal(plain.mask, want.mask) and plain.token_ids is None
    assert torch.allclose(plain.actual_logprobs[want.mask], want.actual_logprobs[want.mask], atol=1e-5)
    assert [call for call, _ in served.client.calls] == ["compute_logprobs"] * 3  # the cheapest call is enough

    top, want = served.score(prompts, completions, top_k=5), local.score(prompts, completions, top_k=5)
    assert torch.equal(top.token_ids[want.mask], want.token_ids[want.mask])
    assert torch.allclose(top.logprobs[want.mask], want.logprobs[want.mask], atol=1e-5)
    assert torch.allclose(top.actual_logprobs[want.mask], want.actual_logprobs[want.mask], atol=1e-5)


def test_a_teacher_on_tinker_scores_tokens_the_caller_names(model, prompts):
    completions = [[12, 13, 14], [20], [5, 6, 7, 8, 9]]
    named = [[[3, 40], [7], [9, 10, 11]], [[4, 5]], [[30], [31], [32], [33], [34, 35]]]
    served = TinkerModel(client(model), sdk=fake_tinker)
    got = served.score(prompts, completions, candidate_ids=named)
    want = LocalModel(model, PAD, EOS).score(prompts, completions, candidate_ids=named)
    assert torch.equal(got.token_ids, want.token_ids)
    assert torch.allclose(got.logprobs[got.token_ids >= 0], want.logprobs[want.token_ids >= 0], atol=1e-5)
    assert torch.allclose(got.actual_logprobs[want.mask], want.actual_logprobs[want.mask], atol=1e-5)
    asked = [details for call, details in served.client.calls if call == "sample"]
    assert len(asked) == 3 and all(a["named"] and a["max_tokens"] == 1 and a["include_prompt_logprobs"] for a in asked)


def test_a_teacher_on_tinker_says_what_it_cannot_do(model, prompts):
    served = TinkerModel(client(model), sdk=fake_tinker)
    with pytest.raises(NotImplementedError, match="full logits"):
        served.score(prompts, [[5], [6], [7]], dense=True)
    with pytest.raises(NotImplementedError, match="temperature 1"):
        served.score(prompts, [[5], [6], [7]], temperature=0.7)
    assert "dense" not in served.capabilities and "candidates" in served.capabilities


def test_sampling_on_tinker(model, prompts):
    torch.manual_seed(0)
    plain = TinkerModel(client(model), sdk=fake_tinker).sample(prompts, max_new_tokens=4, temperature=0.7)
    assert [len(c) <= 4 for c in plain.completion_ids] == [True] * 3 and plain.top_ids is None
    assert not plain.logprobs_are_raw  # not known to be the model's own, so not said to be
    assert all(len(lp) == len(c) for lp, c in zip(plain.logprobs, plain.completion_ids))

    torch.manual_seed(0)
    sampler = TinkerModel(
        client(model, tempered_sample_logprobs=False), sdk=fake_tinker, sample_top_k=6, raw_sample_logprobs=True
    )
    drawn = sampler.sample(prompts, max_new_tokens=4, stop_token_ids=[EOS])
    scored = LocalModel(model, PAD, EOS).score(drawn.prompt_ids, drawn.completion_ids, top_k=6)
    assert drawn.logprobs_are_raw
    for b, completion in enumerate(drawn.completion_ids):
        assert drawn.logprobs[b] == pytest.approx(scored.actual_logprobs[b, : len(completion)].tolist(), abs=1e-5)
        assert drawn.top_ids[b] == scored.token_ids[b, : len(completion)].tolist()  # the model's own top tokens


def test_the_tokenizer_of_a_model_on_tinker_can_be_checked(model, tokenizer):
    check_tokenizer(TinkerModel(client(model, tokenizer), sdk=fake_tinker), tokenizer)


def test_without_the_sdk_the_error_says_what_to_install(model, monkeypatch):
    monkeypatch.setitem(sys.modules, "tinker", None)
    with pytest.raises(ImportError, match=r"nanodistillation\[tinker\]"):
        TinkerModel(client(model))
