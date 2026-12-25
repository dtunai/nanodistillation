"""Multi-GPU and distributed training support: DDP, FSDP/DTensor helpers, device_map, gradient checkpointing."""

from __future__ import annotations

import contextlib
import os
import socket
import tempfile
import warnings

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import TrainingArguments

import nanodistillation as nd
from conftest import EOS, PAD, make_model, make_tokenizer
from nanodistillation import NanoDistillationTrainer, SelfTeacher
from nanodistillation import distributed as dist_utils
from nanodistillation.backends import LocalModel, SGLangServer
from nanodistillation.backends.local import completion_logits
from nanodistillation.distributed import (
    full_param_tensor,
    full_params_context,
    inference_context,
    is_zero3,
    model_input_device,
    needs_synced_gpus,
    unwrap_model,
)
from nanodistillation.step import end_token_ids
from nanodistillation.testing import FakeServer


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_unwrap_model_peels_compile_and_keeps_plain_submodules(student):
    class PlainWithModuleAttr(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.module = inner

    class CompiledLike:
        def __init__(self, inner):
            self._orig_mod = inner

    class DeepSpeedEngine:
        def __init__(self, inner):
            self.module = inner

    plain = PlainWithModuleAttr(student)
    assert unwrap_model(plain) is plain  # regular nn.Module with `.module` must not be unwrapped
    assert unwrap_model(CompiledLike(student)) is student
    assert unwrap_model(CompiledLike(DeepSpeedEngine(student))) is student


def test_model_input_device_reads_embeddings_and_device_map(student):
    assert model_input_device(student) == torch.device("cpu")

    class MapOnly(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.hf_device_map = {"embed": "cpu", "head": "cpu"}
            self.p = torch.nn.Parameter(torch.zeros(1))

    assert model_input_device(MapOnly()) == torch.device("cpu")


def test_gradient_checkpointing_keeps_generate_fast_and_trains(student, tokenizer, rows, tmp_path):
    student.gradient_checkpointing_enable()
    student.config.use_cache = False

    seen_generate_use_cache = []
    orig_generate = student.generate

    def spy_generate(*args, **kwargs):
        seen_generate_use_cache.append(kwargs.get("use_cache"))
        return orig_generate(*args, **kwargs)

    student.generate = spy_generate
    LocalModel(student, PAD, EOS).sample([[2, 5, 9]], max_new_tokens=3)
    assert seen_generate_use_cache == [True]
    assert student.config.use_cache is False  # config itself stays False for training

    student.generate = orig_generate
    args = TrainingArguments(
        output_dir=str(tmp_path),
        max_steps=2,
        per_device_train_batch_size=2,
        learning_rate=1e-3,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
        gradient_checkpointing=True,
        disable_tqdm=True,
    )
    trainer = NanoDistillationTrainer(
        student, args, rows * 2, tokenizer, nd.get("sdft", teacher_kind="ema"), max_completion_length=4
    )
    trainer.train()
    assert trainer.state.global_step == 2


def test_self_teacher_device_and_dtensor_full_tensor(student):
    with pytest.raises(ValueError, match="live self-teacher"):
        SelfTeacher(student, PAD, EOS, kind="live", device="cpu")

    st = SelfTeacher(student, PAD, EOS, kind="ema", update_rate=0.5, device="cpu")
    assert all(not p.requires_grad for p in st.model.parameters())

    class FakeDTensor:
        def __init__(self, tensor):
            self._tensor = tensor

        def detach(self):
            return self

        def full_tensor(self):
            return self._tensor

    class FakeFSDP2Model:
        def __init__(self, base):
            self._base = base

        def parameters(self):
            return [FakeDTensor(p.detach() + 2.0) for p in self._base.parameters()]

    before = [p.detach().clone() for p in st.model.parameters()]
    assert st.step(FakeFSDP2Model(student), global_step=1) is True
    for old, new in zip(before, st.model.parameters()):
        assert torch.allclose(new, old + 1.0)
    assert torch.equal(full_param_tensor(FakeDTensor(torch.tensor([1.0, 2.0]))), torch.tensor([1.0, 2.0]))


def test_completion_logits_uses_logits_device(student):
    # Verify completion_logits does not crash and returns tensors on logits.device.
    logits, targets, mask = completion_logits(student, [[2, 5, 9], [2, 7]], [[3, 4], [6]], PAD)
    assert targets.device == logits.device
    assert mask.device == logits.device


def test_fsdp1_context_distinguishes_inference_from_full_params(student, monkeypatch):
    calls = []

    class FakeFSDP1:
        def __init__(self, inner):
            self.module = inner

        @classmethod
        @contextlib.contextmanager
        def summon_full_params(cls, module, *, writeback=True, recurse=True):
            calls.append((writeback, recurse))
            yield

    monkeypatch.setattr(dist_utils, "_FSDP1", FakeFSDP1)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)

    wrapped = FakeFSDP1(student)
    assert needs_synced_gpus(wrapped) is True

    with inference_context(wrapped) as unwrapped:
        assert unwrapped is student
    with full_params_context(wrapped) as unwrapped:
        assert unwrapped is student
    assert calls == [(False, False), (False, True)]


def test_zero3_detection_and_synced_gpus(student, monkeypatch):
    class DeepSpeedEngine:
        def __init__(self, inner, stage):
            self.module = inner
            self._stage = stage

        def zero_optimization_stage(self):
            return self._stage

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)

    z2 = DeepSpeedEngine(student, 2)
    z3 = DeepSpeedEngine(student, 3)
    assert is_zero3(z2) is False
    assert needs_synced_gpus(z2) is False
    assert is_zero3(z3) is True
    assert needs_synced_gpus(z3) is True


def test_trainer_disables_legacy_dataparallel_and_resets_batch_size(student, tokenizer, rows, tmp_path, monkeypatch):
    args = TrainingArguments(
        output_dir=str(tmp_path),
        max_steps=1,
        per_device_train_batch_size=2,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
        disable_tqdm=True,
    )
    # Trigger _setup_devices first, then simulate a 2-GPU single-process launch where Trainer would use DataParallel.
    _ = args.n_gpu
    args._n_gpu = 2
    assert args.train_batch_size == 4

    with pytest.warns(RuntimeWarning, match="DataParallel is disabled"):
        trainer = NanoDistillationTrainer(student, args, rows, tokenizer, "sdft", max_completion_length=4)
    assert trainer.args.n_gpu == 1
    assert trainer._train_batch_size == 2

    # When a teacher intentionally lives on another device, DataParallel is disabled silently without a warning.
    args2 = TrainingArguments(
        output_dir=str(tmp_path / "split"),
        max_steps=1,
        per_device_train_batch_size=2,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
        disable_tqdm=True,
    )
    _ = args2.n_gpu
    args2._n_gpu = 2
    monkeypatch.setattr("nanodistillation.training.trainer._teacher_on_other_device", lambda teacher, dev: True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer2 = NanoDistillationTrainer(student, args2, rows, tokenizer, "sdft", max_completion_length=4)
    assert trainer2.args.n_gpu == 1
    assert trainer2._train_batch_size == 2
    assert not [w for w in caught if "DataParallel" in str(w.message)]


def _ddp_step_worker(rank: int, world_size: int, port: int, result_dir: str):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(0)
        base = make_model(0)
        base.generation_config.eos_token_id = [EOS, 4]
        ddp_student = DDP(base)
        tokenizer = make_tokenizer()

        # end_token_ids must unwrap DDP so generation_config.eos_token_id is preserved.
        assert end_token_ids(tokenizer, ddp_student) == [EOS, 4]

        # Asymmetric keep across ranks (rank 0 keeps rows, rank 1 keeps none) must not deadlock DDP!
        rows = [{"prompt": "w5 w9"}, {"prompt": "w7 w8"}]
        teacher = SelfTeacher(ddp_student, PAD, EOS, kind="base")

        def asymmetric_reward(batch_rows, completions):
            return [1.0 if rank == 0 else 0.0 for _ in completions]

        torch.manual_seed(10 + rank)
        loss, metrics = nd.distill_step(
            ddp_student,
            tokenizer,
            rows,
            nd.get("sdpo"),
            teacher=teacher,
            reward_fn=asymmetric_reward,
            num_generations=2,
            max_completion_length=4,
        )
        loss.backward()
        assert (rank == 0 and metrics["distilled_fraction"] > 0.0) or (
            rank == 1 and metrics["distilled_fraction"] == 0.0
        )

        # Gradients must be synchronized and identical on both ranks after backward.
        grads = [p.grad.detach().clone() for p in base.parameters() if p.grad is not None]
        assert grads and any(g.abs().sum() > 0 for g in grads)
        torch.save(grads, os.path.join(result_dir, f"grads_{rank}.pt"))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_ddp_distill_step_and_asymmetric_keep():
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(_ddp_step_worker, args=(2, port, tmp), nprocs=2, join=True)
        g0 = torch.load(os.path.join(tmp, "grads_0.pt"), weights_only=True)
        g1 = torch.load(os.path.join(tmp, "grads_1.pt"), weights_only=True)
        assert len(g0) == len(g1)
        for a, b in zip(g0, g1):
            assert torch.allclose(a, b, atol=1e-6)


def _ddp_trainer_worker(rank: int, world_size: int, port: int, server_url: str, result_dir: str):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        tokenizer = make_tokenizer()
        rows = [
            {"prompt": "w5 w9 w11", "privileged_context": "w20 w21"},
            {"prompt": "w7 w8", "privileged_context": "w22 w23"},
            {"prompt": "w30 w31", "privileged_context": "w24 w25"},
            {"prompt": "w12 w13", "privileged_context": "w26 w27"},
        ]

        # 1) DDP self-distillation with EMA teacher
        torch.manual_seed(0)
        student_ema = make_model(0)
        args_ema = TrainingArguments(
            output_dir=os.path.join(result_dir, f"ema_{rank}"),
            max_steps=2,
            per_device_train_batch_size=1,
            learning_rate=1e-3,
            logging_steps=1,
            save_strategy="no",
            report_to=[],
            use_cpu=True,
            disable_tqdm=True,
            ddp_find_unused_parameters=False,
        )
        trainer_ema = NanoDistillationTrainer(
            student_ema,
            args_ema,
            rows,
            tokenizer,
            nd.get("sdft", teacher_kind="ema"),
            max_completion_length=4,
            teacher_device="cpu",
        )
        trainer_ema.train()
        torch.save(
            {
                "student": [p.detach().clone() for p in student_ema.parameters()],
                "teacher": [p.detach().clone() for p in trainer_ema.teacher.model.parameters()],
            },
            os.path.join(result_dir, f"ema_{rank}.pt"),
        )

        # 2) DDP with a shared served teacher (check_tokenizer runs on rank 0 only)
        torch.manual_seed(0)
        student_srv = make_model(0)
        args_srv = TrainingArguments(
            output_dir=os.path.join(result_dir, f"srv_{rank}"),
            max_steps=2,
            per_device_train_batch_size=1,
            learning_rate=1e-3,
            logging_steps=1,
            save_strategy="no",
            report_to=[],
            use_cpu=True,
            disable_tqdm=True,
            ddp_find_unused_parameters=False,
        )
        trainer_srv = NanoDistillationTrainer(
            student_srv,
            args_srv,
            rows,
            tokenizer,
            "opd_topk",
            teacher=SGLangServer(server_url),
            max_completion_length=4,
        )
        trainer_srv.train()
        trainer_srv.save_model(os.path.join(result_dir, "saved_srv"))
        torch.save(
            [p.detach().clone() for p in student_srv.parameters()],
            os.path.join(result_dir, f"srv_{rank}.pt"),
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_ddp_trainer_ema_and_served_teacher():
    port = _free_port()
    tokenizer = make_tokenizer()
    teacher = make_model(1)
    with FakeServer(teacher, PAD, EOS, tokenizer=tokenizer) as server, tempfile.TemporaryDirectory() as tmp:
        mp.spawn(_ddp_trainer_worker, args=(2, port, server.base_url, tmp), nprocs=2, join=True)

        # Tokenizer check ran only on rank 0 (4 probe texts + special tokens, NOT 2x).
        tokenize_calls = sum(1 for path, _ in server.requests if path == "/tokenize")
        single_rank_calls = tokenize_calls
        assert single_rank_calls > 0
        # Verify against a fresh single check_tokenizer call count
        before = len(server.requests)
        from nanodistillation.backends import check_tokenizer

        check_tokenizer(SGLangServer(server.base_url), tokenizer)
        expected_calls = sum(1 for path, _ in server.requests[before:] if path == "/tokenize")
        assert single_rank_calls == expected_calls

        # Both ranks must hold identical student and EMA teacher weights after DDP training.
        ema0 = torch.load(os.path.join(tmp, "ema_0.pt"), weights_only=True)
        ema1 = torch.load(os.path.join(tmp, "ema_1.pt"), weights_only=True)
        for a, b in zip(ema0["student"], ema1["student"]):
            assert torch.allclose(a, b, atol=1e-6)
        for a, b in zip(ema0["teacher"], ema1["teacher"]):
            assert torch.allclose(a, b, atol=1e-6)

        srv0 = torch.load(os.path.join(tmp, "srv_0.pt"), weights_only=True)
        srv1 = torch.load(os.path.join(tmp, "srv_1.pt"), weights_only=True)
        for a, b in zip(srv0, srv1):
            assert torch.allclose(a, b, atol=1e-6)
