"""Helpers for multi-GPU training: DDP, FSDP (v1 and v2), DeepSpeed, `torch.compile`, and `device_map` sharding."""

from __future__ import annotations

import contextlib
import os

import torch

try:
    from torch.distributed.fsdp import FullyShardedDataParallel as _FSDP1
except ImportError:  # pragma: no cover - PyTorch builds without FSDP
    _FSDP1 = None

try:
    from torch.distributed.fsdp import FSDPModule as _FSDP2
except ImportError:  # pragma: no cover - older PyTorch builds without FSDP2
    _FSDP2 = None


def _strip_compile(model):
    while model is not None and hasattr(model, "_orig_mod"):
        model = model._orig_mod
    return model


def unwrap_model(model):
    """Peel DDP, DataParallel, FSDP, DeepSpeed and `torch.compile` wrappers off a model."""
    while model is not None:
        if hasattr(model, "_orig_mod"):
            model = model._orig_mod
        elif isinstance(model, (torch.nn.parallel.DistributedDataParallel, torch.nn.DataParallel)):
            model = model.module
        elif _FSDP1 is not None and isinstance(model, _FSDP1):
            model = model.module
        elif type(model).__name__ == "DeepSpeedEngine" and hasattr(model, "module"):
            model = model.module
        else:
            break
    return model


def is_fsdp1(model) -> bool:
    """Whether `model` is wrapped in PyTorch FSDP v1 (`FullyShardedDataParallel`)."""
    current = _strip_compile(model)
    return _FSDP1 is not None and isinstance(current, _FSDP1)


def is_fsdp2(model) -> bool:
    """Whether `model` uses PyTorch FSDP2 (`FSDPModule`)."""
    current = _strip_compile(model)
    return _FSDP2 is not None and isinstance(current, _FSDP2)


def is_zero3(model) -> bool:
    """Whether `model` is a DeepSpeed ZeRO-3 engine."""
    current = _strip_compile(model)
    if type(current).__name__ != "DeepSpeedEngine":
        return False
    stage = getattr(current, "zero_optimization_stage", None)
    return callable(stage) and stage() == 3


def is_distributed_wrapped(model) -> bool:
    """Whether `model` is wrapped for multi-process data-parallel or sharded training (DDP, FSDP or DeepSpeed)."""
    current = _strip_compile(model)
    if isinstance(current, torch.nn.parallel.DistributedDataParallel):
        return True
    if is_fsdp1(current) or is_fsdp2(current):
        return True
    return type(current).__name__ == "DeepSpeedEngine"


def needs_synced_gpus(model) -> bool:
    """Whether `model.generate` must pass `synced_gpus=True` so ranks whose parameters are sharded per-step
    (FSDP v1/v2 or DeepSpeed ZeRO-3) stay in lockstep when sequences end at different lengths."""
    if not (is_fsdp1(model) or is_fsdp2(model) or is_zero3(model)):
        return False
    return (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    )


@contextlib.contextmanager
def inference_context(model):
    """Yield an unwrapped model ready for `.generate()` or no-grad scoring.

    For DDP this peels the wrapper so inference does not touch DDP hooks. For FSDP v1 it summons only the root
    module's parameters (`recurse=False`, as TRL does) so nested `auto_wrap` FSDP layers run their own forward
    unshard/reshard hooks without conflicting with `SUMMON_FULL_PARAMS`.
    """
    current = _strip_compile(model)
    if _FSDP1 is not None and isinstance(current, _FSDP1):
        with _FSDP1.summon_full_params(current, writeback=False, recurse=False):
            yield unwrap_model(current)
        return
    yield unwrap_model(model)


@contextlib.contextmanager
def full_params_context(model):
    """Yield an unwrapped model with every parameter materialized for reading (for example, an EMA update), without
    running `.forward()`.

    Summons all nested parameters (`recurse=True`) under FSDP v1 and gathers ZeRO-3 parameters under DeepSpeed.
    """
    current = _strip_compile(model)
    if _FSDP1 is not None and isinstance(current, _FSDP1):
        with _FSDP1.summon_full_params(current, writeback=False, recurse=True):
            yield unwrap_model(current)
        return
    if is_zero3(current):
        import deepspeed

        with deepspeed.zero.GatheredParameters(list(current.parameters()), modifier_rank=None):
            yield unwrap_model(current)
        return
    yield unwrap_model(model)


def model_input_device(model) -> torch.device:
    """The device that receives `input_ids`: the input embedding's device for a model sharded across GPUs with
    `device_map`, otherwise the device of the model's first parameter."""
    unwrapped = unwrap_model(model)
    get_embeddings = getattr(unwrapped, "get_input_embeddings", None)
    if callable(get_embeddings):
        embeddings = get_embeddings()
        weight = getattr(embeddings, "weight", None)
        if isinstance(weight, torch.Tensor) and weight.device.type != "meta":
            return weight.device
    device_map = getattr(unwrapped, "hf_device_map", None)
    if isinstance(device_map, dict):
        for target in device_map.values():
            if target not in {"disk", "meta"}:
                return torch.device(f"cuda:{target}" if isinstance(target, int) else target)
    return next(model.parameters()).device


def full_param_tensor(param: torch.Tensor) -> torch.Tensor:
    """Detached full tensor of a parameter, gathering an FSDP2 `DTensor` when needed."""
    detached = param.detach()
    return detached.full_tensor() if hasattr(detached, "full_tensor") else detached


def dist_info() -> tuple[int, int, int]:
    """Return `(rank, local_rank, world_size)` from `torch.distributed` or `torchrun` environment variables."""
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), local_rank, torch.distributed.get_world_size()
    return int(os.environ.get("RANK", "0")), local_rank, int(os.environ.get("WORLD_SIZE", "1"))
