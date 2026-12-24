"""The step, run by a transformers Trainer."""

import torch
from transformers import TrainingArguments

import nanodistillation as nd
from conftest import EOS, PAD
from nanodistillation import NanoDistillationTrainer
from nanodistillation.backends import LocalModel, SGLangServer
from nanodistillation.testing import FakeServer


def arguments(tmp_path, steps=3):
    return TrainingArguments(
        output_dir=str(tmp_path),
        max_steps=steps,
        per_device_train_batch_size=2,
        learning_rate=1e-3,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
        disable_tqdm=True,
    )


def test_self_distillation_with_a_moving_average_teacher(student, tokenizer, rows, tmp_path):
    torch.manual_seed(0)
    start = [p.detach().clone() for p in student.parameters()]
    trainer = NanoDistillationTrainer(
        student, arguments(tmp_path), rows * 2, tokenizer, nd.get("sdft", teacher_kind="ema"), max_completion_length=4
    )
    trainer.train()
    assert trainer.state.global_step == 3
    logged = [entry for entry in trainer.state.log_history if "distill/completion_length" in entry]
    assert logged and all(
        key in logged[0] for key in ("distill/teacher_logprob", "distill/student_logprob", "distill/distilled_fraction")
    )
    assert any(not torch.equal(a, b) for a, b in zip(start, student.parameters()))  # the student learned
    assert any(not torch.equal(a, b) for a, b in zip(start, trainer.teacher.model.parameters()))  # the teacher followed
    assert all(not p.requires_grad for p in trainer.teacher.model.parameters())


def test_distillation_from_a_served_teacher_with_a_datasets_dataset(student, teacher, tokenizer, tmp_path):
    from datasets import Dataset

    torch.manual_seed(0)
    data = Dataset.from_dict({"prompt": ["w5 w9", "w7 w8 w10", "w30", "w12 w13"]})
    with FakeServer(teacher, PAD, EOS) as server:
        trainer = NanoDistillationTrainer(
            student,
            arguments(tmp_path, steps=2),
            data,
            tokenizer,
            "opd_topk",
            teacher=SGLangServer(server.base_url),
            max_completion_length=4,
        )
        trainer.train()
        assert trainer.state.global_step == 2
        assert (
            sum(1 for path, _ in server.requests if path == "/generate") == 4
        )  # two steps of two rows, one request each


def test_trainer_checks_its_teacher(student, teacher, tokenizer, rows, tmp_path):
    import pytest

    with pytest.raises(ValueError):
        NanoDistillationTrainer(student, arguments(tmp_path), rows, tokenizer, "opd")
    with pytest.raises(ValueError):
        NanoDistillationTrainer(
            student, arguments(tmp_path), rows, tokenizer, "sdft", teacher=LocalModel(teacher, PAD, EOS)
        )
