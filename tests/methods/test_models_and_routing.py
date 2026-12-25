"""What a chat model with a thinking switch and several end tokens needs from the step, the guard on a served teacher's
tokenizer, the default teacher of a router, and the top-k recipe of arXiv 2604.13016."""

import warnings

import pytest
import torch
from transformers import TrainingArguments

import nanodistillation as nd
from conftest import EOS, PAD, VOCAB, make_tokenizer
from nanodistillation import NanoDistillationTrainer, Router, distill_step
from nanodistillation.backends import LocalModel, ServerError, SGLangServer, VLLMServer, check_tokenizer
from nanodistillation.integrations.trl import rollout_func
from nanodistillation.step import end_token_ids
from nanodistillation.testing import FakeServer

THINK = 40  # the token the toy chat template writes when thinking is switched on
CHAT = [{"prompt": [{"role": "user", "content": "w7 w8"}]}, {"prompt": [{"role": "user", "content": "w5 w9 w11"}]}]


class Recording(LocalModel):
    """A local model that keeps what it was asked."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sampled, self.scored, self.stops = [], [], []

    def sample(self, prompt_ids, **kwargs):
        self.sampled += [list(p) for p in prompt_ids]
        self.stops.append(kwargs.get("stop_token_ids"))
        return super().sample(prompt_ids, **kwargs)

    def score(self, prompt_ids, completion_ids, **kwargs):
        self.scored += [list(p) for p in prompt_ids]
        return super().score(prompt_ids, completion_ids, **kwargs)


@pytest.fixture()
def switch_tokenizer():
    tokenizer = make_tokenizer()
    tokenizer.chat_template = "{% if thinking %}w40 {% endif %}{% for m in messages %}{{ m['content'] }} {% endfor %}"
    return tokenizer


def arguments(tmp_path):
    return TrainingArguments(
        output_dir=str(tmp_path),
        max_steps=1,
        per_device_train_batch_size=2,
        learning_rate=1e-3,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
        disable_tqdm=True,
    )


# ---------------------------------------------------------------------------------------------- the thinking switch


def test_chat_template_arguments_reach_the_template(switch_tokenizer):
    messages = CHAT[0]["prompt"]
    assert nd.encode_prompt(switch_tokenizer, messages) == [7, 8]
    assert nd.encode_prompt(switch_tokenizer, messages, thinking=True) == [THINK, 7, 8]
    assert nd.encode_prompt(switch_tokenizer, "w7 w8", thinking=True) == [7, 8]  # a text prompt has no template


@pytest.mark.parametrize(
    "student_args,teacher_args,student_thinks,teacher_thinks",
    [
        (None, None, False, False),
        ({"thinking": True}, None, True, True),
        ({"thinking": True}, {}, True, False),
        (None, {"thinking": True}, False, True),
    ],
)
def test_student_and_teacher_can_be_shown_different_templates(
    student_args, teacher_args, student_thinks, teacher_thinks, student, teacher, switch_tokenizer
):
    torch.manual_seed(0)
    sampler, scorer = Recording(student, PAD, EOS), Recording(teacher, PAD, EOS)
    loss, _ = distill_step(
        student,
        switch_tokenizer,
        CHAT,
        nd.get("opd"),
        teacher=scorer,
        sampler=sampler,
        max_completion_length=3,
        chat_template_kwargs=student_args,
        teacher_chat_template_kwargs=teacher_args,
    )
    assert torch.isfinite(loss)
    assert [p[0] == THINK for p in sampler.sampled] == [student_thinks] * 2
    assert [p[0] == THINK for p in scorer.scored] == [teacher_thinks] * 2
    assert [p[-2:] for p in sampler.sampled] == [p[-2:] for p in scorer.scored]  # the rest of the prompt is the same


def test_a_self_teacher_can_think_while_the_student_does_not(student, switch_tokenizer):
    """The setting the OPSD paper describes: the same weights, the teacher shown more and allowed to think."""
    torch.manual_seed(0)
    rows = [{**row, "privileged_context": "w20 w21"} for row in CHAT]
    teacher = nd.SelfTeacher(student, PAD, EOS, kind="base")
    teacher.scorer = Recording(teacher.model, PAD, EOS)
    loss, metrics = distill_step(
        student,
        switch_tokenizer,
        rows,
        nd.get("opsd"),
        teacher=teacher,
        max_completion_length=3,
        teacher_chat_template_kwargs={"thinking": True},
    )
    assert torch.isfinite(loss) and metrics["distilled_fraction"] == 1.0
    assert all(p[0] == THINK and 20 in p for p in teacher.scorer.scored)


def test_the_trainer_and_the_trl_bridge_pass_them_on(student, teacher, switch_tokenizer, tmp_path):
    torch.manual_seed(0)
    scorer = Recording(teacher, PAD, EOS)
    trainer = NanoDistillationTrainer(
        student,
        arguments(tmp_path),
        CHAT,
        switch_tokenizer,
        "opd",
        teacher=scorer,
        max_completion_length=3,
        chat_template_kwargs={"thinking": True},
        teacher_chat_template_kwargs={},
        stop_token_ids=[EOS, 9],
    )
    trainer.train()
    assert scorer.scored and all(p[0] != THINK for p in scorer.scored)
    assert trainer.generation["chat_template_kwargs"] == {"thinking": True} and trainer.generation[
        "stop_token_ids"
    ] == [EOS, 9]

    class TRLTrainer:  # what `rollout_func` reads from a TRL trainer
        processing_class, model, chat_template_kwargs = switch_tokenizer, student, {"thinking": True}
        args = TrainingArguments(output_dir=str(tmp_path), report_to=[])

    sampler = Recording(student, PAD, EOS)
    student.generation_config.eos_token_id = [EOS, 9]
    out = rollout_func(sampler, max_new_tokens=3)([row["prompt"] for row in CHAT], TRLTrainer)
    assert all(p[0] == THINK for p in out["prompt_ids"]) and sampler.stops == [[EOS, 9]]


# ------------------------------------------------------------------------------------------------ several end tokens


def test_end_tokens_come_from_the_tokenizer_and_the_generation_config(student, tokenizer):
    assert end_token_ids(tokenizer) == [EOS] and end_token_ids(tokenizer, student) == [EOS]
    student.generation_config.eos_token_id = [9, EOS, 12]  # an end-of-turn token next to the end-of-text token
    assert end_token_ids(tokenizer, student) == [EOS, 9, 12]
    student.generation_config.eos_token_id = 9
    assert end_token_ids(tokenizer, student) == [EOS, 9]
    student.generation_config.eos_token_id = None
    assert end_token_ids(tokenizer, student) == [EOS]


def test_sampling_stops_at_any_end_token(student, tokenizer, rows):
    torch.manual_seed(0)
    free = (
        LocalModel(student, PAD, EOS)
        .sample([nd.encode_prompt(tokenizer, r["prompt"]) for r in rows] * 4, max_new_tokens=8, stop_token_ids=[EOS])
        .completion_ids
    )
    common = max(
        range(3, VOCAB), key=lambda token: sum(token in c[:-1] for c in free)
    )  # a token that occurs inside completions
    assert sum(common in c[:-1] for c in free) >= 2

    student.generation_config.eos_token_id = [EOS, common]
    sampler, scorer = Recording(student, PAD, EOS), Recording(student, PAD, EOS)
    torch.manual_seed(0)
    loss, metrics = distill_step(
        student,
        tokenizer,
        rows,
        nd.get("opd"),
        teacher=scorer,
        sampler=sampler,
        max_completion_length=8,
        num_generations=4,
    )
    assert sampler.stops == [[EOS, common]] and torch.isfinite(loss)
    drawn = LocalModel(student, PAD, [EOS, common])
    torch.manual_seed(0)
    completions = drawn.sample(sampler.sampled, max_new_tokens=8).completion_ids
    assert all(EOS not in c[:-1] and common not in c[:-1] for c in completions)  # nothing follows an end token
    assert any(c[-1] == common and len(c) < 8 for c in completions)  # and the second end token does end completions
    assert metrics["completion_length"] == sum(map(len, completions)) / len(completions)  # the step sampled the same

    sampler = Recording(student, PAD, EOS)
    distill_step(
        student,
        tokenizer,
        rows,
        nd.get("opd"),
        teacher=scorer,
        sampler=sampler,
        max_completion_length=3,
        stop_token_ids=[11],
    )
    assert sampler.stops == [[11]]  # named end tokens replace the default


# ------------------------------------------------------------------------------------ a served teacher's tokenizer


def other_tokenizer(swap_special: bool):
    """The toy tokenizer with other ids: the special tokens swapped, or the words in reverse order."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = {f"w{i}": i if swap_special else VOCAB + 2 - i for i in range(3, VOCAB)}
    vocab = {"<pad>": PAD, "<eos>": 2 if swap_special else EOS, "<bos>": EOS if swap_special else 2, **words}
    inner = Tokenizer(models.WordLevel(vocab, unk_token="<pad>"))
    inner.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=inner, pad_token="<pad>", eos_token="<eos>", bos_token="<bos>")


@pytest.mark.parametrize("client", [SGLangServer, VLLMServer])
def test_a_served_tokenizer_is_compared_with_the_students(client, teacher, tokenizer):
    with FakeServer(teacher, PAD, EOS, tokenizer=tokenizer) as server:
        served = client(server.base_url)
        assert served.tokenize("w5 w9 <eos>") == [5, 9, EOS]
        check_tokenizer(served, tokenizer)
        sent = [p for path, p in server.requests if path == "/tokenize"]
        assert sent and all(p["add_special_tokens"] is False and isinstance(p["prompt"], str) for p in sent)
        assert ("model" in sent[0]) == (client is VLLMServer)
    with FakeServer(teacher, PAD, EOS, tokenizer=other_tokenizer(swap_special=True)) as server:
        with pytest.raises(ValueError, match="disagree on '<eos>'|disagree on '<bos>'"):
            check_tokenizer(client(server.base_url), tokenizer)
    with FakeServer(teacher, PAD, EOS, tokenizer=other_tokenizer(swap_special=False)) as server:
        check_tokenizer(
            client(server.base_url), tokenizer
        )  # the default texts do not reach these words: evidence, not proof
        with pytest.raises(ValueError, match="disagree on 'w5 w9'"):
            check_tokenizer(client(server.base_url), tokenizer, texts=["w5 w9"])
    with FakeServer(teacher, PAD, EOS) as server:
        with pytest.raises(ServerError):
            client(server.base_url).tokenize("w5")  # a server without the route says so


def test_the_trainer_refuses_a_served_teacher_with_another_tokenizer(student, teacher, tokenizer, rows, tmp_path):
    with FakeServer(teacher, PAD, EOS, tokenizer=other_tokenizer(swap_special=True)) as server:
        with pytest.raises(ValueError, match="one tokenizer"):
            NanoDistillationTrainer(
                student, arguments(tmp_path), rows, tokenizer, "opd", teacher=SGLangServer(server.base_url)
            )
        with pytest.raises(ValueError, match="one tokenizer"):
            NanoDistillationTrainer(
                student,
                arguments(tmp_path),
                rows,
                tokenizer,
                "mopd",
                teacher={"math": LocalModel(teacher, PAD, EOS), "code": SGLangServer(server.base_url)},
            )
        NanoDistillationTrainer(
            student,
            arguments(tmp_path),
            rows,
            tokenizer,
            "opd",
            teacher=SGLangServer(server.base_url),
            check_teacher_tokenizer=False,
        )
    with FakeServer(teacher, PAD, EOS, tokenizer=tokenizer) as server, warnings.catch_warnings():
        warnings.simplefilter("error")
        NanoDistillationTrainer(
            student, arguments(tmp_path), rows, tokenizer, "opd", teacher=SGLangServer(server.base_url)
        )
    with FakeServer(teacher, PAD, EOS) as server:
        with pytest.warns(RuntimeWarning, match="could not be compared"):
            NanoDistillationTrainer(
                student, arguments(tmp_path), rows, tokenizer, "opd", teacher=SGLangServer(server.base_url)
            )


# ---------------------------------------------------------------------------------------------- the default teacher


def test_a_router_has_a_default_teacher(student, teacher, tokenizer, rows):
    math, code, rest = (Recording(teacher, PAD, EOS) for _ in range(3))
    router = Router({"math": math, "code": code, "default": rest})
    assert router.default == "default"
    assert router.route([{"teacher_id": "math"}, {"teacher_id": "law"}, {}, {"teacher_id": None}]) == [
        "math",
        "default",
        "default",
        "default",
    ]
    assert Router({"math": math, "code": code}, default="code").route([{"teacher_id": "law"}, {}]) == ["code", "code"]
    with pytest.raises(KeyError, match="none is the default"):
        Router({"math": math}).route([{}])
    with pytest.raises(KeyError, match="none is the default"):
        Router({"math": math}).route([{"teacher_id": "law"}])
    with pytest.raises(KeyError, match="is not one of"):
        Router({"math": math}, default="law")

    torch.manual_seed(0)
    mixed = [rows[0], {"prompt": "w7 w8"}, {"prompt": "w30 w31", "teacher_id": "law"}]
    loss, metrics = distill_step(
        student, tokenizer, mixed, nd.get("mopd"), teacher={"math": math, "default": rest}, max_completion_length=4
    )
    assert torch.isfinite(loss) and metrics["teacher_missing"] == 0.0
    assert len(math.scored) == 1 and len(rest.scored) == 2 and not code.scored


# ------------------------------------------------------------------------------- the top-k loss of arXiv 2604.13016


def test_the_student_top_k_recipe_is_equation_5(student, teacher, tokenizer, rows):
    """`S = TopK(p, k)` on the student, both distributions renormalized on S, the loss `KL(p_S || q_S)`."""
    method = nd.get("opd_student_topk")
    assert (method.objective.mode, method.objective.alpha, method.objective.top_k, method.objective.add_tail) == (
        "student_topk",
        1.0,
        16,
        False,
    )
    torch.manual_seed(0)
    student_logits = torch.randn(2, 5, VOCAB, dtype=torch.float64, requires_grad=True)
    teacher_logits = torch.randn(2, 5, VOCAB, dtype=torch.float64)
    mask = torch.tensor([[True] * 5, [True, True, True, False, False]])
    targets = torch.randint(0, VOCAB, (2, 5))
    signal = nd.TeacherSignal.from_logits(teacher_logits, targets, mask, keep_logits=True)
    loss = method.objective(student_logits, targets, signal)

    p, q = torch.softmax(student_logits, -1), torch.softmax(teacher_logits, -1)
    support = torch.topk(p, 16, dim=-1).indices
    p_s, q_s = p.gather(-1, support), q.gather(-1, support)
    p_s, q_s = p_s / p_s.sum(-1, keepdim=True), q_s / q_s.sum(-1, keepdim=True)
    by_hand = ((p_s * (p_s.log() - q_s.log())).sum(-1) * mask).sum() / mask.sum()
    tolerance = (
        1e-12 if loss.dtype == torch.float64 else 1e-6
    )  # the PyTorch path works in float32, the C kernel in the type it is given
    assert abs(float(loss) - float(by_hand)) < tolerance and float(loss) > 0
    (grad,) = torch.autograd.grad(loss, student_logits)
    (expected,) = torch.autograd.grad(by_hand, student_logits)
    assert torch.allclose(grad, expected, atol=tolerance, rtol=0) and bool((grad[1, 3:] == 0).all())

    torch.manual_seed(1)
    student.eval()
    prompts = [nd.encode_prompt(tokenizer, r["prompt"]) for r in rows]
    rollouts = LocalModel(student, PAD, EOS).sample(prompts, max_new_tokens=5)
    local, _ = distill_step(student, tokenizer, rows, method, teacher=LocalModel(teacher, PAD, EOS), rollouts=rollouts)
    with FakeServer(teacher, PAD, EOS) as server:
        served, _ = distill_step(
            student, tokenizer, rows, method, teacher=SGLangServer(server.base_url), rollouts=rollouts
        )
        sent = [p for path, p in server.requests if path == "/generate"]
        assert all(
            len(row) == 16 for p in sent for row in p["token_ids_logprob_rows"]
        )  # the teacher is asked for the student's top 16
        with pytest.raises(NotImplementedError):
            distill_step(student, tokenizer, rows, method, teacher=VLLMServer(server.base_url), rollouts=rollouts)
    assert abs(float(local) - float(served)) < 1e-5
    local.backward()
    assert any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in student.parameters())
