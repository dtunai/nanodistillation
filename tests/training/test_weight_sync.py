"""Tests for optional served-sampler weight sync (`WeightSync`, `sync_weights`, `NanoDistillationTrainer`)."""

from __future__ import annotations

import contextlib
import os
import shutil
import socket
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import TrainingArguments

from conftest import EOS, PAD, make_model, make_tokenizer
from nanodistillation import NanoDistillationTrainer, WeightSync, sync_weights
from nanodistillation import sync as sync_mod
from nanodistillation.backends import ServerError, SGLangServer, VLLMServer
from nanodistillation.backends.http import post_control
from nanodistillation.testing import FakeServer


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_post_control_accepts_plain_text_and_empty_responses():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0)
            self.send_response(200)
            self.end_headers()
            if self.path == "/flush_cache":
                self.wfile.write(b"Cache flushed.\n")
            elif self.path == "/empty":
                pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        assert post_control(f"{base}/flush_cache") == {"message": "Cache flushed."}
        assert post_control(f"{base}/empty") == {}
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_sglang_disk_weight_sync_reloads_real_weights_and_cleans_staging(student, teacher, tmp_path):
    assert any(not torch.equal(a, b) for a, b in zip(student.parameters(), teacher.parameters()))
    with FakeServer(teacher, PAD, EOS) as server:
        client = SGLangServer(server.base_url, admin_api_key="secret")
        mode = sync_weights(student, client, staging_dir=tmp_path)
        assert mode == "disk"
        for a, b in zip(student.parameters(), server.local.model.parameters()):
            assert torch.allclose(a, b)

        # Persistent WeightSync rotates staging dirs and cleans up its private temp dir on close().
        with WeightSync(client, sync_steps=2) as syncer:
            assert syncer.step(student, global_step=1) is False
            assert syncer.step(student, global_step=2) is True
            root = syncer._staging_root
            first_stage = syncer._prev_stage
            assert first_stage is not None and first_stage.is_dir()
            assert syncer.step(student, global_step=4) is True
            assert not first_stage.exists()
            assert syncer._prev_stage is not None and syncer._prev_stage.is_dir()
        assert root is not None and not root.exists()


def test_lora_weight_sync_sglang_and_vllm(student, teacher, tmp_path):
    # Mark model as PEFT-like so mode="auto" selects "lora" automatically.
    student.peft_config = {"default": object()}
    with FakeServer(teacher, PAD, EOS) as server:
        sg = SGLangServer(server.base_url)
        with WeightSync(sg, staging_dir=tmp_path / "sg", lora_name="student_lora") as syncer:
            assert syncer.sync(student) == "lora"
            assert sg.lora_path == "student_lora_v1"
            assert "student_lora_v1" in server.loaded_loras
            assert syncer.sync(student) == "lora"
            assert sg.lora_path == "student_lora_v2"
            assert "student_lora_v1" not in server.loaded_loras
            assert "student_lora_v2" in server.loaded_loras

        vllm = VLLMServer(server.base_url)
        with WeightSync(vllm, mode="lora", staging_dir=tmp_path / "vllm", lora_name="student_lora") as syncer:
            assert syncer.sync(student) == "lora"
            assert vllm.model == "student_lora"
            assert "student_lora" in server.loaded_loras
            assert any(path == "/reset_prefix_cache" for path, _ in server.requests)
            load_reqs = [payload for path, payload in server.requests if path == "/v1/load_lora_adapter"]
            assert load_reqs and load_reqs[-1]["load_inplace"] is True


def test_vllm_nccl_weight_sync_with_mock_client(student):
    events: list[tuple] = []

    class FakeNCCLClient:
        def __init__(self, base_url, group_port):
            events.append(("construct", base_url, group_port))

        def init_communicator(self, device):
            events.append(("init", str(device)))

        @contextlib.contextmanager
        def weight_update(self):
            events.append(("start_update",))
            yield
            events.append(("finish_update",))

        def update_named_param(self, name, tensor):
            events.append(("param", name, tuple(tensor.shape)))

        def reset_prefix_cache(self):
            events.append(("reset_cache",))

        def close_communicator(self):
            events.append(("close",))

    vllm = VLLMServer("http://127.0.0.1:8001", model="dummy")
    with WeightSync(vllm, group_port=51299, vllm_client_factory=FakeNCCLClient) as syncer:
        assert syncer.sync(student) == "nccl"
        assert syncer.sync(student) == "nccl"  # communicator initialized once, reused on second sync

    assert events.count(("construct", "http://127.0.0.1:8001", 51299)) == 1
    assert events.count(("init", "cpu")) == 1
    assert events.count(("start_update",)) == 2
    assert events.count(("finish_update",)) == 2
    assert events.count(("reset_cache",)) == 2
    assert events[-1] == ("close",)
    param_names = {e[1] for e in events if e[0] == "param"}
    assert param_names == {name for name, _ in student.named_parameters()}


def test_trainer_sync_sampler_steps_end_to_end(student, teacher, tokenizer, rows, tmp_path):
    with pytest.raises(ValueError, match="sync_sampler_steps"):
        NanoDistillationTrainer(
            student,
            TrainingArguments(output_dir=str(tmp_path), max_steps=1, use_cpu=True, report_to=[], save_strategy="no"),
            rows,
            tokenizer,
            "sdft",
            sync_sampler_steps=1,
        )

    rollout_model = make_model(2)  # intentionally starts with different weights than student
    with (
        FakeServer(teacher, PAD, EOS, tokenizer=tokenizer) as t_srv,
        FakeServer(rollout_model, PAD, EOS, tokenizer=tokenizer) as s_srv,
    ):
        args = TrainingArguments(
            output_dir=str(tmp_path / "run"),
            max_steps=2,
            per_device_train_batch_size=2,
            learning_rate=1e-2,
            logging_steps=1,
            save_strategy="no",
            report_to=[],
            use_cpu=True,
            disable_tqdm=True,
        )
        trainer = NanoDistillationTrainer(
            student,
            args,
            rows * 2,
            tokenizer,
            "opd_topk",
            teacher=SGLangServer(t_srv.base_url),
            sampler=SGLangServer(s_srv.base_url),
            sync_sampler_steps=1,
            max_completion_length=4,
        )
        trainer.train()
        assert trainer.state.global_step == 2
        reloads = [p for path, p in s_srv.requests if path == "/update_weights_from_disk"]
        assert len(reloads) == 2
        # Rollout server must hold the trained student's final weights after step 2.
        for a, b in zip(student.parameters(), s_srv.local.model.parameters()):
            assert torch.allclose(a, b)


def _ddp_sync_worker(rank: int, world_size: int, port: int, teacher_url: str, sampler_url: str, result_dir: str):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(0)
        student = make_model(0)
        tokenizer = make_tokenizer()
        rows = [
            {"prompt": "w5 w9 w11"},
            {"prompt": "w7 w8"},
            {"prompt": "w30 w31"},
            {"prompt": "w12 w13"},
        ]
        args = TrainingArguments(
            output_dir=os.path.join(result_dir, f"run_{rank}"),
            max_steps=2,
            per_device_train_batch_size=1,
            learning_rate=1e-2,
            logging_steps=1,
            save_strategy="no",
            report_to=[],
            use_cpu=True,
            disable_tqdm=True,
            ddp_find_unused_parameters=False,
        )
        trainer = NanoDistillationTrainer(
            student,
            args,
            rows,
            tokenizer,
            "opd_topk",
            teacher=SGLangServer(teacher_url),
            sampler=SGLangServer(sampler_url),
            sync_sampler_steps=1,
            max_completion_length=4,
        )
        trainer.train()
        if rank == 0:
            torch.save([p.detach().clone() for p in student.parameters()], os.path.join(result_dir, "student.pt"))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_ddp_weight_sync_updates_shared_server_once_per_step():
    port = _free_port()
    tokenizer = make_tokenizer()
    teacher = make_model(1)
    rollout_model = make_model(2)
    with (
        FakeServer(teacher, PAD, EOS, tokenizer=tokenizer) as t_srv,
        FakeServer(rollout_model, PAD, EOS, tokenizer=tokenizer) as s_srv,
        tempfile.TemporaryDirectory() as tmp,
    ):
        mp.spawn(_ddp_sync_worker, args=(2, port, t_srv.base_url, s_srv.base_url, tmp), nprocs=2, join=True)
        # 2 optimizer steps across 2 DDP ranks -> shared rollout server reloaded exactly 2 times (not 4).
        reloads = [p for path, p in s_srv.requests if path == "/update_weights_from_disk"]
        assert len(reloads) == 2
        trained = torch.load(os.path.join(tmp, "student.pt"), weights_only=True)
        for a, b in zip(trained, s_srv.local.model.parameters()):
            assert torch.allclose(a, b)


def test_default_staging_root_skips_small_dev_shm(monkeypatch):
    monkeypatch.setattr(os, "access", lambda p, m: True)
    monkeypatch.setattr(sync_mod.Path, "is_dir", lambda self: str(self) == "/dev/shm")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(total=64 * 1024**2, used=0, free=64 * 1024**2))
    root, owns = sync_mod._default_staging_root(needed_bytes=512 * 1024**2)
    try:
        assert owns is True
        assert not str(root).startswith("/dev/shm")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_vllm_lora_sync_tolerates_404_on_reset_prefix_cache(student, teacher, tmp_path, monkeypatch):
    with FakeServer(teacher, PAD, EOS) as server:
        vllm = VLLMServer(server.base_url)

        def fail_404():
            raise ServerError(f"{vllm.base_url}/reset_prefix_cache answered 404: Not Found")

        monkeypatch.setattr(vllm, "reset_prefix_cache", fail_404)
        with WeightSync(vllm, mode="lora", staging_dir=tmp_path) as syncer:
            with pytest.warns(RuntimeWarning, match="no /reset_prefix_cache"):
                syncer.sync(student)
            # Warning fires once, not on every step.
            syncer.sync(student)
            assert vllm.model == "nanodistillation_student"


def test_trainer_checks_served_sampler_tokenizer(student, teacher, tokenizer, rows, tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    # A tokenizer with swapped special-token ids so check_tokenizer fails on the sampler.
    vocab = {"<pad>": PAD, "<eos>": 2, "<bos>": EOS, **{f"w{i}": i for i in range(3, 48)}}
    inner = Tokenizer(models.WordLevel(vocab, unk_token="<pad>"))
    inner.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    wrong_tok = PreTrainedTokenizerFast(tokenizer_object=inner, pad_token="<pad>", eos_token="<eos>", bos_token="<bos>")

    with (
        FakeServer(teacher, PAD, EOS, tokenizer=tokenizer) as t_srv,
        FakeServer(student, PAD, EOS, tokenizer=wrong_tok) as s_srv,
    ):
        args = TrainingArguments(output_dir=str(tmp_path), max_steps=1, use_cpu=True, report_to=[], save_strategy="no")
        with pytest.raises(ValueError, match="disagree"):
            NanoDistillationTrainer(
                student,
                args,
                rows,
                tokenizer,
                "opd_topk",
                teacher=SGLangServer(t_srv.base_url),
                sampler=SGLangServer(s_srv.base_url),
            )


def test_save_stage_uses_full_params_context_without_accelerator(student, teacher, tmp_path, monkeypatch):
    entered = []
    orig = sync_mod.full_params_context

    @contextlib.contextmanager
    def spy_context(model):
        entered.append(model)
        with orig(model) as unwrapped:
            yield unwrapped

    monkeypatch.setattr(sync_mod, "full_params_context", spy_context)
    with FakeServer(teacher, PAD, EOS) as server:
        sync_weights(student, SGLangServer(server.base_url), staging_dir=tmp_path)
    assert entered == [student]


def test_nccl_sync_raises_on_empty_fsdp_state_dict(student):
    class EmptyFSDPAccelerator:
        state = SimpleNamespace(fsdp_plugin=object(), deepspeed_plugin=None)

        def get_state_dict(self, model):
            return {}

    vllm = VLLMServer("http://127.0.0.1:8001", model="dummy")
    with WeightSync(vllm, mode="nccl") as syncer, pytest.raises(RuntimeError, match="FULL_STATE_DICT"):
        syncer.sync(student, accelerator=EmptyFSDPAccelerator())
