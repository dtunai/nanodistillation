"""The objectives must mean what TRL's own helpers mean, and what the definitions say."""

import math
import os

import pytest
import torch

os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")

from nanodistillation.objectives import (
    Objective,
    add_tail_bucket,
    divergence,
    iw_opd_weights,
    reduce,
    sampled_token_loss,
)
from nanodistillation.signals import TeacherSignal

torch.manual_seed(0)
B, T, V = 3, 5, 17


def batch():
    student = torch.randn(B, T, V)
    teacher = torch.randn(B, T, V)
    ids = torch.randint(0, V, (B, T))
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[1, 3:] = False
    return student, teacher, ids, mask


def test_divergence_is_forward_and_reverse_kl():
    s, t, _, _ = batch()
    ls, lt = torch.log_softmax(s, -1), torch.log_softmax(t, -1)
    forward = (lt.exp() * (lt - ls)).sum(-1)
    reverse = (ls.exp() * (ls - lt)).sum(-1)
    assert torch.allclose(divergence(ls, lt, 0.0), forward, atol=1e-5)
    assert torch.allclose(divergence(ls, lt, 1.0), reverse, atol=1e-5)
    mid = divergence(ls, lt, 0.5)
    assert (mid >= -1e-6).all() and (mid <= math.log(2) + 1e-5).all()
    assert torch.allclose(divergence(ls, ls, 0.3), torch.zeros(B, T), atol=1e-6)


def test_tail_bucket_sums_to_one():
    s, _, _, _ = batch()
    top = torch.topk(torch.log_softmax(s, -1), 4, dim=-1).values
    assert torch.allclose(add_tail_bucket(top).exp().sum(-1), torch.ones(B, T), atol=1e-5)


def test_matches_trl_helpers():
    loss_utils = pytest.importorskip("trl.experimental.sdft.loss_utils")
    s, t, ids, mask = batch()
    signal = TeacherSignal.from_logits(t, ids, mask)
    for alpha in (0.0, 0.5, 1.0):
        ours = Objective(mode="full_logits", alpha=alpha).per_token(s, ids, signal)
        theirs = loss_utils.compute_full_logit_self_distillation_loss(s, t, distillation_alpha=alpha)
        assert torch.allclose(ours, theirs, atol=1e-5), alpha
        for tail in (True, False):
            ours = Objective(mode="student_topk", alpha=alpha, top_k=5, add_tail=tail).per_token(s, ids, signal)
            theirs = loss_utils.compute_topk_self_distillation_loss(
                s, t, distillation_topk=5, distillation_alpha=alpha, distillation_add_tail=tail
            )
            assert torch.allclose(ours, theirs, atol=1e-5), (alpha, tail)
    ours = Objective(mode="sampled_token").per_token(s, ids, signal)
    theirs = loss_utils.compute_sampled_token_self_distillation_loss(s, t, ids, distillation_alpha=1.0)
    assert torch.allclose(ours[mask], theirs[mask], atol=1e-5)


def test_sampled_token_gradient_is_the_reverse_kl_gradient_in_expectation():
    torch.manual_seed(1)
    logits = torch.randn(1, 1, 6, requires_grad=True)
    teacher = torch.randn(1, 1, 6)
    exact = divergence(torch.log_softmax(logits, -1), torch.log_softmax(teacher, -1), 1.0).sum()
    (g_exact,) = torch.autograd.grad(exact, logits)
    probs = torch.softmax(logits.detach(), -1)[0, 0]
    g_est = torch.zeros_like(logits)
    for token in range(6):
        ids = torch.tensor([[token]])
        signal = TeacherSignal.from_logits(teacher, ids, torch.ones(1, 1, dtype=torch.bool))
        (g,) = torch.autograd.grad(sampled_token_loss(logits, ids, signal).sum(), logits)
        g_est += probs[token] * g
    assert torch.allclose(g_est, g_exact, atol=1e-5)


def test_teacher_topk_approaches_full_logits_as_k_grows():
    s, t, ids, mask = batch()
    dense = TeacherSignal.from_logits(t, ids, mask)
    full = Objective(mode="full_logits", alpha=0.0).per_token(s, ids, dense)
    sparse = TeacherSignal.from_logits(t, ids, mask, keep_logits=False, top_k=V)
    whole = Objective(mode="teacher_topk", alpha=0.0, add_tail=False).per_token(s, ids, sparse)
    assert torch.allclose(whole, full, atol=1e-4)
    few = TeacherSignal.from_logits(t, ids, mask, keep_logits=False, top_k=4)
    assert Objective(mode="teacher_topk", alpha=0.0, add_tail=True).per_token(s, ids, few).shape == (B, T)


def test_sparse_signal_lookup():
    s, t, ids, mask = batch()
    dense = TeacherSignal.from_logits(t, ids, mask)
    sparse = TeacherSignal.from_logits(t, ids, mask, keep_logits=False, top_k=V)
    want = torch.randint(0, V, (B, T, 3))
    assert torch.allclose(dense.logprobs_at(want), sparse.logprobs_at(want), atol=1e-5)
    lists = TeacherSignal.from_lists(
        [[[1, 2], [3]], [[4]]], [[[-0.1, -2.0], [-0.5]], [[-1.0]]], [[-0.1, -0.5], [float("nan")]]
    )
    assert lists.mask.tolist() == [[True, True], [True, False]]
    assert lists.actual_logprobs[1, 0] == -math.inf and lists.token_ids[1, 0, 1] == -1


def test_iw_opd_weights_and_reduce():
    adv = torch.tensor([[1.0, 1.0, 2.0, 0.0]])
    mask = torch.tensor([[True, True, True, False]])
    w = iw_opd_weights(adv, mask, gamma=0.5)
    assert torch.allclose(w[0, :3], torch.tensor([1.5, 1.375, 1.25]))
    assert reduce(torch.tensor([[2.0, 4.0, 6.0, 100.0]]), mask, skip_first=1) == 5.0


def test_objective_rejects_what_cannot_be_computed():
    with pytest.raises(ValueError):
        Objective(mode="sampled_token", alpha=0.5)
    with pytest.raises(ValueError):
        Objective(mode="student_topk")
    s, t, ids, mask = batch()
    sparse = TeacherSignal.from_logits(t, ids, mask, keep_logits=False, top_k=4)
    with pytest.raises(ValueError):
        Objective(mode="full_logits", alpha=0.0).per_token(s, ids, sparse)


def test_clips():
    s, t, ids, mask = batch()
    signal = TeacherSignal.from_logits(t, ids, mask)
    free = Objective(mode="sampled_token").per_token(s, ids, signal)
    clipped = Objective(mode="sampled_token", advantage_clip=0.1).per_token(s, ids, signal)
    student_logp = torch.log_softmax(s, -1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    assert torch.all((clipped / -student_logp).abs()[mask] <= 0.1 + 1e-6) and not torch.allclose(free, clipped)
    full = Objective(mode="full_logits", alpha=0.0).per_token(s, ids, signal)
    capped = Objective(mode="full_logits", alpha=0.0, pointwise_clip=0.01).per_token(s, ids, signal)
    assert torch.all(capped <= full + 1e-6) and torch.all(capped <= 0.01 * V + 1e-6)
    with pytest.raises(ValueError):
        Objective(mode="full_logits", alpha=0.0, advantage_clip=5.0)


def test_reduce_ignores_what_is_not_a_number_at_padded_positions():
    """A padded position may hold anything. Multiplying it by zero would let a NaN or an infinity through."""
    per_token = torch.tensor([[1.0, 3.0, float("nan")], [2.0, float("inf"), float("-inf")]], requires_grad=True)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    loss = reduce(per_token, mask)
    assert float(loss) == pytest.approx(2.0)
    loss.backward()
    assert torch.equal(per_token.grad, mask.float() / 3)


def test_a_signal_from_server_lists():
    """Ragged candidates, a missing log-probability and a NaN: padded with -1 and minus infinity."""
    signal = TeacherSignal.from_lists(
        [[[5, 6], [7]], [[8, 9, 10]]],
        [[[-0.1, None], [float("nan")]], [[-1.0, -2.0, -3.0]]],
        [[-0.1, None], [-1.0]],
    )
    assert signal.mask.tolist() == [[True, True], [True, False]]
    assert signal.token_ids.tolist() == [[[5, 6, -1], [7, -1, -1]], [[8, 9, 10], [-1, -1, -1]]]
    inf = float("-inf")
    assert signal.logprobs.tolist() == [
        [[pytest.approx(-0.1), inf, inf], [inf, inf, inf]],
        [[-1.0, -2.0, -3.0], [inf] * 3],
    ]
    assert signal.actual_logprobs.tolist() == [[pytest.approx(-0.1), inf], [-1.0, inf]]
    assert TeacherSignal.from_lists([[[], []]], [[[], []]], [[-1.0, -2.0]]).token_ids is None
    empty = TeacherSignal.from_lists([], [], [])
    assert empty.mask.shape == (0, 0) and empty.token_ids is None
    with pytest.raises(ValueError, match="2 candidate tokens but 1 log-probabilities"):
        TeacherSignal.from_lists([[[5, 6]]], [[[-0.1]]], [[-0.1]])
