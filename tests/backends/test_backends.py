"""A teacher must say the same thing whether it runs here, behind vLLM or behind SGLang."""

import math

import pytest
import torch

from conftest import EOS, PAD
from nanodistillation.backends import LocalModel, SGLangServer, VLLMServer
from nanodistillation.testing import FakeServer


def test_local_sampling_logprobs_agree_with_scoring(student, prompts):
    torch.manual_seed(0)
    local = LocalModel(student, PAD, EOS)
    rollouts = local.sample(prompts, max_new_tokens=6)
    assert all(1 <= len(c) <= 6 for c in rollouts.completion_ids)
    signal = local.score(prompts, rollouts.completion_ids, dense=True)
    for b, lps in enumerate(rollouts.logprobs):
        assert torch.allclose(signal.actual_logprobs[b, : len(lps)], torch.tensor(lps), atol=1e-4)
    assert signal.logits.shape[:2] == signal.mask.shape and signal.logits.shape[-1] == 48


def test_local_sampling_respects_top_k_and_stops(student, prompts):
    torch.manual_seed(0)
    local = LocalModel(student, PAD, EOS)
    rollouts = local.sample(prompts, max_new_tokens=5, top_k=1)
    again = local.sample(prompts, max_new_tokens=5, top_k=1)
    assert rollouts.completion_ids == again.completion_ids  # top_k=1 is greedy
    assert all(lp < -1e-3 for seq in rollouts.logprobs for lp in seq)  # the model's own log-probabilities, by default
    drawn_from = LocalModel(student, PAD, EOS, sample_logprobs="processed").sample(prompts, max_new_tokens=5, top_k=1)
    assert all(abs(lp) < 1e-5 for seq in drawn_from.logprobs for lp in seq)  # of the distribution sampled from: certain
    stopped = local.sample(prompts, max_new_tokens=5, top_k=1, stop_token_ids=[rollouts.completion_ids[0][0]])
    assert len(stopped.completion_ids[0]) == 1


@pytest.fixture()
def served(teacher):
    with FakeServer(teacher, PAD, EOS) as server:
        yield server


def completions_for(student, prompts):
    torch.manual_seed(3)
    return LocalModel(student, PAD, EOS).sample(prompts, max_new_tokens=5).completion_ids


@pytest.mark.parametrize("flavour", ["vllm", "sglang"])
def test_served_teacher_equals_local_teacher(flavour, student, teacher, prompts, served):
    completions = completions_for(student, prompts)
    local = LocalModel(teacher, PAD, EOS).score(prompts, completions, top_k=4)
    client = VLLMServer(served.base_url) if flavour == "vllm" else SGLangServer(served.base_url)
    remote = client.score(prompts, completions, top_k=4)
    assert remote.mask.tolist() == local.mask.cpu().tolist()
    mask = local.mask.cpu()
    assert torch.allclose(remote.actual_logprobs[mask], local.actual_logprobs.cpu()[mask], atol=1e-4)
    # the same top tokens with the same log-probabilities, whatever else the server added
    for b in range(mask.shape[0]):
        for t in range(int(mask[b].sum())):
            got = dict(zip(remote.token_ids[b, t].tolist(), remote.logprobs[b, t].tolist()))
            for token, value in zip(local.token_ids[b, t].tolist(), local.logprobs[b, t].tolist()):
                assert math.isclose(got[token], value, abs_tol=1e-4)


def test_sglang_scores_tokens_the_caller_names(student, teacher, prompts, served):
    completions = completions_for(student, prompts)
    student_scores = LocalModel(student, PAD, EOS).score(prompts, completions, top_k=3)
    rows = [[student_scores.token_ids[b, t].tolist() for t in range(len(c))] for b, c in enumerate(completions)]
    remote = SGLangServer(served.base_url).score(prompts, completions, candidate_ids=rows)
    local = LocalModel(teacher, PAD, EOS).score(prompts, completions, candidate_ids=rows)
    mask = local.mask.cpu()
    assert torch.equal(remote.token_ids[mask], local.token_ids.cpu()[mask])
    assert torch.allclose(remote.logprobs[mask], local.logprobs.cpu()[mask], atol=1e-4)
    sent = [p for path, p in served.requests if path == "/generate" and p["input_ids"] == prompts[0] + completions[0]][
        0
    ]
    assert sent["sampling_params"]["max_new_tokens"] == 0 and sent["logprob_start_len"] == len(prompts[0]) - 1
    assert len(sent["token_ids_logprob_rows"]) == len(completions[0])


def test_vllm_says_what_it_cannot_do(prompts, served):
    client = VLLMServer(served.base_url)
    with pytest.raises(NotImplementedError):
        client.score(prompts, [[3]] * 3, candidate_ids=[[[1]]] * 3)
    with pytest.raises(NotImplementedError):
        client.score(prompts, [[3]] * 3, dense=True)
    sent = None
    client.score(prompts, [[3, 4]] * 3, top_k=2)
    sent = [p for path, p in served.requests if path == "/v1/completions"][-1]
    assert sent["max_tokens"] == 1 and sent["prompt_logprobs"] == 2 and sent["prompt"][0] == prompts[0] + [3, 4]


@pytest.mark.parametrize("flavour", ["vllm", "sglang"])
def test_served_sampling_reports_its_own_logprobs(flavour, teacher, prompts, served):
    torch.manual_seed(5)
    client = VLLMServer(served.base_url) if flavour == "vllm" else SGLangServer(served.base_url)
    rollouts = client.sample(prompts, max_new_tokens=4)
    assert rollouts.logprobs is not None and [len(c) for c in rollouts.completion_ids] == [
        len(lps) for lps in rollouts.logprobs
    ]
    scored = LocalModel(teacher, PAD, EOS).score(prompts, rollouts.completion_ids)
    for b, lps in enumerate(rollouts.logprobs):
        assert torch.allclose(scored.actual_logprobs[b, : len(lps)].cpu(), torch.tensor(lps), atol=1e-4)


def test_sglang_and_vllm_score_tolerate_null_entries(monkeypatch):
    sg = SGLangServer("http://unused")
    monkeypatch.setattr(
        sg,
        "_generate",
        lambda payload: {
            "meta_info": {
                "input_token_logprobs": [[None, 2, None], [-0.5, 3, None]],
                "input_top_logprobs": [None, [None, [-0.5, 3, None], [-1.0, None, None]]],
            }
        },
    )
    sig_sg = sg.score([[2]], [[3]], top_k=2)
    assert sig_sg.token_ids.tolist() == [[[3]]]
    assert math.isclose(sig_sg.actual_logprobs[0, 0].item(), -0.5, abs_tol=1e-6)

    vllm = VLLMServer("http://unused", model="m")
    monkeypatch.setattr(
        "nanodistillation.backends.vllm.post_json",
        lambda url, payload, timeout, headers: {
            "choices": [
                {
                    "index": 0,
                    "prompt_logprobs": [
                        None,
                        {"3": {"logprob": None, "rank": None}, "4": {"logprob": -0.25, "rank": 1}},
                    ],
                }
            ]
        },
    )
    sig_vllm = vllm.score([[2]], [[3]], top_k=2)
    assert sig_vllm.actual_logprobs[0, 0].item() == -math.inf
    assert math.isclose(sig_vllm.logprobs[0, 0, 1].item(), -0.25, abs_tol=1e-6)


def test_rollout_logprobs_length_mismatch_raises_clear_error(student, teacher, tokenizer, rows):
    import nanodistillation as nd
    from nanodistillation.backends.protocols import Rollouts

    bad = Rollouts(
        prompt_ids=[[2, 5]],
        completion_ids=[[3, 4, 5]],
        logprobs=[[-0.5, -0.6]],  # only 2 logprobs for 3 tokens
        logprobs_are_raw=True,
    )
    with pytest.raises(ValueError, match="log-probabilities"):
        nd.distill_step(
            student,
            tokenizer,
            [rows[0]],
            nd.get("opd"),
            teacher=LocalModel(teacher, PAD, EOS),
            rollouts=bad,
        )
