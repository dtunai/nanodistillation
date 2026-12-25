"""What this library says about TRL must hold for the TRL that is installed."""

import importlib

import pytest
import torch

import nanodistillation as nd
from conftest import EOS, PAD
from nanodistillation.backends import SGLangServer
from nanodistillation.integrations.trl import rollout_func, trl_equivalent
from nanodistillation.testing import FakeServer

trl = pytest.importorskip("trl")


def load(path):
    module, name = path.rsplit(".", 1)
    return getattr(importlib.import_module(module), name)


@pytest.mark.parametrize(
    "name", ["gkd", "mopd", "opd_topk", "iw_opd", "sdft", "sdpo", "opd", "sdft_paper", "sdpo_paper"]
)
def test_the_named_trl_trainer_exists_and_takes_these_settings(name, tmp_path):
    import dataclasses

    equivalent = trl_equivalent(nd.get(name))
    assert load(equivalent["trainer"]).__name__.endswith("Trainer")
    fields = {f.name for f in dataclasses.fields(load(equivalent["config"]))}
    assert set(equivalent["settings"]) <= fields, set(equivalent["settings"]) - fields


def test_opsd_has_no_trl_trainer():
    assert trl_equivalent(nd.get("opsd")) is None


def test_defaults_are_trl_defaults():
    import dataclasses

    for name in ("sdft", "sdpo", "iw_opd", "opd_topk", "opd"):
        equivalent = trl_equivalent(nd.get(name))
        defaults = {f.name: f.default for f in dataclasses.fields(load(equivalent["config"]))}
        for key, value in equivalent["settings"].items():
            assert defaults[key] == value, (name, key, defaults[key], value)


def test_a_trl_trainer_can_sample_through_this_library(student, tokenizer, tmp_path):
    """GRPO from TRL, with its samples drawn from an SGLang-shaped server through `rollout_func`."""
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    torch.manual_seed(0)
    data = Dataset.from_dict({"prompt": ["w5 w9", "w7 w8 w10", "w30", "w12 w13"]})

    def reward_length(completions, **kwargs):
        return [float(len(c.split())) for c in completions]

    with FakeServer(student, PAD, EOS) as server:
        config = GRPOConfig(
            output_dir=str(tmp_path),
            max_steps=1,
            per_device_train_batch_size=4,
            num_generations=2,
            max_completion_length=4,
            learning_rate=1e-4,
            report_to=[],
            save_strategy="no",
            use_cpu=True,
            disable_tqdm=True,
            logging_steps=1,
        )
        trainer = GRPOTrainer(
            model=student,
            reward_funcs=reward_length,
            args=config,
            train_dataset=data,
            processing_class=tokenizer,
            rollout_func=rollout_func(SGLangServer(server.base_url)),
        )
        trainer.train()
        assert trainer.state.global_step == 1
        assert any(path == "/generate" for path, _ in server.requests)
