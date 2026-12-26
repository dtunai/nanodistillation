"""Every recipe runs one step, gives the student a gradient and leaves the teacher alone."""

import pytest
import torch

import nanodistillation as nd
from conftest import EOS, PAD, make_model
from nanodistillation import Method, Objective, PrivilegedContext, Reprompt, SelfTeacher, distill_step
from nanodistillation.backends import LocalModel, SGLangServer, VLLMServer
from nanodistillation.step import pick_solutions
from nanodistillation.testing import FakeServer


def has_gradient(model):
    return any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in model.parameters())


def test_registry_lists_and_extends():
    assert nd.available() == [
        "gkd",
        "iw_opd",
        "mopd",
        "opd",
        "opd_student_topk",
        "opd_topk",
        "opsd",
        "sdft",
        "sdft_paper",
        "sdpo",
        "sdpo_paper",
    ]
    for name in nd.available():
        method = nd.get(name)
        assert method.reference and method.name == name

    @nd.register("my_method")
    def my_method():
        return Method(
            name="my_method", teacher="external", objective=Objective(mode="teacher_topk", alpha=0.5, top_k=4)
        )

    assert "my_method" in nd.available() and nd.get("my_method").objective.top_k == 4
    nd.unregister("my_method")
    assert "my_method" not in nd.available()


@pytest.mark.parametrize("name", ["opd", "gkd", "opd_topk", "iw_opd"])
def test_external_teacher_methods(name, student, teacher, tokenizer, rows):
    torch.manual_seed(0)
    loss, metrics = distill_step(
        student, tokenizer, rows, nd.get(name), teacher=LocalModel(teacher, PAD, EOS), max_completion_length=5
    )
    assert torch.isfinite(loss) and metrics["distilled_fraction"] == 1.0 and metrics["teacher_missing"] == 0.0
    loss.backward()
    assert has_gradient(student) and not has_gradient(teacher)


@pytest.mark.parametrize("flavour", ["vllm", "sglang"])
@pytest.mark.parametrize("name", ["opd", "opd_topk", "iw_opd"])
def test_served_teacher_methods(name, flavour, student, teacher, tokenizer, rows):
    torch.manual_seed(0)
    with FakeServer(teacher, PAD, EOS) as server:
        client = VLLMServer(server.base_url) if flavour == "vllm" else SGLangServer(server.base_url)
        loss, metrics = distill_step(student, tokenizer, rows, nd.get(name), teacher=client, max_completion_length=5)
    assert torch.isfinite(loss) and metrics["teacher_missing"] == 0.0
    loss.backward()
    assert has_gradient(student)


def test_a_served_teacher_gives_the_same_loss_as_a_local_one(student, teacher, tokenizer, rows):
    torch.manual_seed(1)
    student.eval()  # no dropout, so that two passes over the same samples are comparable
    prompts = [nd.encode_prompt(tokenizer, r["prompt"]) for r in rows]
    rollouts = LocalModel(student, PAD, EOS).sample(prompts, max_new_tokens=5)
    local = LocalModel(teacher, PAD, EOS)
    with FakeServer(teacher, PAD, EOS) as server:
        for name in ("opd", "iw_opd"):
            want, _ = distill_step(student, tokenizer, rows, nd.get(name), teacher=local, rollouts=rollouts)
            for client in (VLLMServer(server.base_url), SGLangServer(server.base_url)):
                got, _ = distill_step(student, tokenizer, rows, nd.get(name), teacher=client, rollouts=rollouts)
                assert torch.allclose(got, want, atol=1e-4), (name, type(client).__name__)
        # the student's own top tokens, scored by a served teacher: SGLang can, vLLM cannot
        on_student_support = Method(
            name="x", teacher="external", objective=Objective(mode="student_topk", alpha=0.5, top_k=5, add_tail=True)
        )
        want, _ = distill_step(student, tokenizer, rows, on_student_support, teacher=local, rollouts=rollouts)
        got, _ = distill_step(
            student, tokenizer, rows, on_student_support, teacher=SGLangServer(server.base_url), rollouts=rollouts
        )
        assert torch.allclose(got, want, atol=1e-4)
        with pytest.raises(NotImplementedError):
            distill_step(
                student, tokenizer, rows, on_student_support, teacher=VLLMServer(server.base_url), rollouts=rollouts
            )
        with pytest.raises(NotImplementedError):
            distill_step(
                student, tokenizer, rows, nd.get("gkd"), teacher=VLLMServer(server.base_url), rollouts=rollouts
            )


def test_routed_teachers(student, teacher, tokenizer, rows):
    torch.manual_seed(0)
    other = make_model(2)
    with FakeServer(other, PAD, EOS) as server:
        teachers = {"math": LocalModel(teacher, PAD, EOS), "code": SGLangServer(server.base_url)}
        loss, metrics = distill_step(
            student, tokenizer, rows, nd.get("mopd"), teacher=teachers, max_completion_length=4
        )
        assert torch.isfinite(loss) and metrics["teacher_missing"] == 0.0
        asked = [p for path, p in server.requests if path == "/generate"]
        assert len(asked) == 1  # only the row routed to "code" went to that teacher
    with pytest.raises(KeyError):
        distill_step(
            student,
            tokenizer,
            [{"prompt": "w5", "teacher_id": "law"}],
            nd.get("mopd"),
            teacher={"math": LocalModel(teacher, PAD, EOS)},
        )


@pytest.mark.parametrize(
    "name,kind",
    [("sdft", "base"), ("sdft", "ema"), ("sdft", "live"), ("opsd", "base"), ("opsd", "live"), ("sdft_paper", "ema")],
)
def test_self_teaching_methods(name, kind, student, tokenizer, rows):
    torch.manual_seed(0)
    method = nd.get(name, teacher_kind=kind) if name in {"sdft", "opsd"} else nd.get(name)
    self_teacher = SelfTeacher(student, PAD, EOS, kind=method.self_teacher)
    loss, metrics = distill_step(
        student, tokenizer, rows + [{"prompt": "w40 w41"}], method, teacher=self_teacher, max_completion_length=5
    )
    assert (
        torch.isfinite(loss) and metrics["distilled_fraction"] == 0.75
    )  # the row with no privileged context is left out
    loss.backward()
    assert has_gradient(student)
    if kind != "live":
        assert not has_gradient(self_teacher.model)


def test_the_privileged_teacher_differs_from_the_plain_one(student, tokenizer, rows):
    view = PrivilegedContext()
    assert view.teacher_prompt(rows[0]) == "w5 w9 w11\n\nw20 w21"
    assert view.teacher_prompt(rows[1])[0]["content"] == "w7 w8\n\nw22" and rows[1]["prompt"][0]["content"] == "w7 w8"
    assert view.teacher_prompt({"prompt": "w5"}) is None
    r = Reprompt()
    assert r.teacher_prompt({"prompt": "w5"}) is None
    assert (
        r.teacher_prompt({"prompt": "w5"}, solution="w6")
        == "w5\nCorrect solution:\n\nw6\n\n\n\nCorrectly solve the original question.\n"
    )
    assert "feedback from your unsuccessful earlier attempt" in r.teacher_prompt(
        {"prompt": "w5", "privileged_context": "w9"}
    )


def trl_sdpo_choice(rewards, group_size, threshold, dont_reprompt_self):
    """The demonstration TRL 1.20's SDPO trainer picks for each sample, written out from its source."""
    chosen = []
    for i in range(len(rewards)):
        start = (i // group_size) * group_size
        successful = [
            j
            for j in range(start, start + group_size)
            if not (dont_reprompt_self and j == i) and rewards[j] >= threshold
        ]
        chosen.append(successful[0] if successful else None)
    return chosen


def test_sdpo_picks_the_demonstration_trl_picks():
    assert pick_solutions(["a", "b", "c", "d"], [1.0, 0.0, 0.0, 0.0], 2, 1.0, False) == [None, "a", None, None]
    # two successes in one group teach each other; a sample never sees its own attempt
    assert pick_solutions(["a", "b", "c", "d"], [1.0, 1.0, 0.0, 0.0], 4, 1.0, False) == ["b", "a", "a", "a"]
    assert pick_solutions(["a", "b"], [1.0, 1.0], 2, 1.0, True) == ["a", "a"]
    generator = torch.Generator().manual_seed(0)
    for group_size in (1, 2, 4, 8):
        rewards = (torch.rand(64, generator=generator) > 0.6).float().tolist()
        texts = [f"t{i}" for i in range(64)]
        for own in (False, True):
            want = [
                None if j is None else texts[j]
                for j in trl_sdpo_choice(rewards, group_size, 1.0, dont_reprompt_self=not own)
            ]
            assert pick_solutions(texts, rewards, group_size, 1.0, own) == want


def test_no_update_when_the_student_already_is_the_teacher(student, tokenizer, rows):
    """With the teacher at the student's own weights, the sampled-token loss must leave the student alone, whatever
    temperature the samples were drawn at and whatever temperature the objective compares at."""
    import copy

    student.eval()
    same = copy.deepcopy(student)
    opd = nd.get("opd")
    for sampling_temperature, objective_temperature in [(1.0, 1.0), (0.7, 1.0), (1.3, 1.0), (0.7, 0.5)]:
        torch.manual_seed(3)
        method = opd.with_objective(temperature=objective_temperature)
        student.zero_grad()
        loss, _ = distill_step(
            student,
            tokenizer,
            rows * 3,
            method,
            teacher=LocalModel(same, PAD, EOS),
            temperature=sampling_temperature,
            top_p=0.9,
            max_completion_length=8,
        )
        loss.backward()
        largest = max(float(p.grad.abs().max()) for p in student.parameters() if p.grad is not None)
        assert largest < 1e-5, (sampling_temperature, objective_temperature, largest)


def test_sampled_logprobs_are_the_models_own_by_default(student, prompts):
    student.eval()
    for mode in ("raw", "processed"):
        torch.manual_seed(5)
        rollouts = LocalModel(student, PAD, EOS, sample_logprobs=mode).sample(
            prompts, max_new_tokens=6, temperature=0.6
        )
        own = LocalModel(student, PAD, EOS).score(prompts, rollouts.completion_ids).actual_logprobs
        recorded = torch.tensor([lp for seq in rollouts.logprobs for lp in seq])
        scored = torch.cat([own[b, : len(seq)] for b, seq in enumerate(rollouts.logprobs)])
        assert torch.allclose(recorded, scored, atol=1e-4) == (mode == "raw")


def test_a_missing_teacher_logprob_is_an_error_not_a_silent_loss():
    from nanodistillation.objectives import sampled_token_loss
    from nanodistillation.signals import TeacherSignal

    logits, ids = torch.randn(1, 3, 8), torch.tensor([[1, 2, 3]])
    signal = TeacherSignal(torch.tensor([[-1.0, float("-inf"), -2.0]]), torch.ones(1, 3, dtype=torch.bool))
    with pytest.raises(ValueError, match="no log-probability for 1 of 3"):
        sampled_token_loss(logits, ids, signal)
    signal.mask = torch.tensor([[True, False, True]])  # a padded position may be unknown
    assert torch.isfinite(sampled_token_loss(logits, ids, signal)[signal.mask]).all()


def test_sdpo_uses_a_successful_attempt_as_the_teacher(student, tokenizer, rows):
    torch.manual_seed(0)
    calls = []

    def reward(batch_rows, texts):
        calls.append(len(texts))
        return [1.0 if i % 2 == 0 else 0.0 for i in range(len(texts))]  # the first sample of each pair succeeds

    method = nd.get("sdpo")
    self_teacher = SelfTeacher(student, PAD, EOS, kind="ema", update_rate=0.5)
    loss, metrics = distill_step(
        student,
        tokenizer,
        rows,
        method,
        teacher=self_teacher,
        reward_fn=reward,
        num_generations=2,
        max_completion_length=4,
    )
    assert calls == [6] and metrics["distilled_fraction"] == 0.5 and metrics["reward"] == 0.5
    loss.backward()
    assert has_gradient(student)
    before = next(self_teacher.model.parameters()).clone()
    with torch.no_grad():
        for p in student.parameters():
            p.add_(0.1)
    assert self_teacher.step(student, global_step=1)
    assert torch.allclose(next(self_teacher.model.parameters()), before + 0.05, atol=1e-6)
    with pytest.raises(ValueError):
        distill_step(student, tokenizer, rows, method, teacher=self_teacher)


def test_the_student_moves_towards_the_teacher(tokenizer):
    torch.manual_seed(0)
    student, teacher = make_model(0), make_model(1)
    scorer = LocalModel(teacher, PAD, EOS)
    rows = [{"prompt": "w5 w9 w11"}, {"prompt": "w7 w8"}, {"prompt": "w30 w31"}, {"prompt": "w12 w13 w14"}]
    method = nd.get("gkd", alpha=1.0)
    optimizer = torch.optim.Adam(student.parameters(), lr=3e-3)
    losses = []
    for _ in range(40):
        loss, _ = distill_step(student, tokenizer, rows, method, teacher=scorer, max_completion_length=6)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss))
    assert sum(losses[-8:]) / 8 < 0.5 * sum(losses[:8]) / 8, (losses[:3], losses[-3:])


def test_the_published_forms(student, tokenizer, rows):
    """OPSD is a capped forward KL from the frozen starting weights; the papers' SDFT and SDPO differ from TRL's defaults."""
    opsd, sdft_paper, sdpo_paper, mopd = (
        nd.get("opsd", pointwise_clip=0.05),
        nd.get("sdft_paper", skip_first=2),
        nd.get("sdpo_paper"),
        nd.get("mopd"),
    )
    assert (opsd.objective.alpha, opsd.objective.mode, opsd.self_teacher) == (0.0, "full_logits", "base")
    assert (sdft_paper.objective.alpha, sdft_paper.self_teacher, sdft_paper.objective.skip_first) == (0.0, "ema", 2)
    assert (sdpo_paper.objective.mode, sdpo_paper.objective.alpha, sdpo_paper.objective.top_k) == (
        "student_topk",
        0.5,
        100,
    )
    assert mopd.objective.advantage_clip == 5.0
    torch.manual_seed(0)
    student.eval()
    teacher = SelfTeacher(student, PAD, EOS, kind="base")
    with torch.no_grad():
        for p in student.parameters():
            p.add_(0.05 * torch.randn_like(p))  # the student has moved away from where it started
    prompts = [nd.encode_prompt(tokenizer, r["prompt"]) for r in rows]
    rollouts = LocalModel(student, PAD, EOS).sample(prompts, max_new_tokens=5)
    capped, _ = distill_step(student, tokenizer, rows, opsd, teacher=teacher, rollouts=rollouts)
    free, _ = distill_step(student, tokenizer, rows, nd.get("opsd"), teacher=teacher, rollouts=rollouts)
    assert 0 < float(capped) <= float(free)

    def reward(batch_rows, texts):
        return [1.0 if i % 2 == 0 else 0.0 for i in range(len(texts))]

    loss, metrics = distill_step(
        student,
        tokenizer,
        rows,
        sdpo_paper,
        teacher=SelfTeacher(student, PAD, EOS, kind="ema"),
        reward_fn=reward,
        num_generations=2,
        max_completion_length=4,
    )
    assert (
        torch.isfinite(loss) and metrics["distilled_fraction"] == 1.0
    )  # failures get the sibling's solution, successes their feedback


class _ShortTeacher:
    """A teacher that answers for one position fewer than the longest completion has, as a server does when the
    sequence does not fit its context."""

    capabilities = frozenset({"score", "top_k"})

    def __init__(self, drop_tokens_at=None):
        self.drop_tokens_at = drop_tokens_at

    def score(self, prompt_ids, completion_ids, *, top_k=0, **_):
        from nanodistillation.signals import TeacherSignal

        longest = max(len(c) for c in completion_ids)
        cut = longest if self.drop_tokens_at is not None else longest - 1
        ids = [[[3, 4] for _ in c[:cut]] for c in completion_ids]
        lps = [[[-0.5, -1.5] for _ in c[:cut]] for c in completion_ids]
        if self.drop_tokens_at is not None:
            ids[0][self.drop_tokens_at], lps[0][self.drop_tokens_at] = [], []
        return TeacherSignal.from_lists(ids, lps, [[-1.0] * len(c[:cut]) for c in completion_ids])


def test_a_teacher_that_answers_short_is_an_error(student, tokenizer, rows):
    torch.manual_seed(0)
    with pytest.raises(ValueError, match="cuts a sequence short"):
        distill_step(student, tokenizer, rows, nd.get("opd"), teacher=_ShortTeacher(), max_completion_length=5)


def test_a_position_without_teacher_tokens_is_an_error_not_a_zero(student, tokenizer, rows):
    torch.manual_seed(0)
    with pytest.raises(ValueError, match="reported no tokens at 1 of"):
        distill_step(
            student, tokenizer, rows, nd.get("opd_topk", top_k=2), teacher=_ShortTeacher(0), max_completion_length=5
        )
