"""Optional weight synchronization from a training student to served rollout servers (SGLang or vLLM).

Keeping a served student sampler on-policy without Ray or Megatron:

- **SGLang full weights (`mode="disk"`)**: saves a checkpoint to a fast staging directory (`/dev/shm` on Linux when
  writable, or `staging_dir`) and calls `SGLangServer.update_weights_from_disk`.
- **LoRA hot-swap (`mode="lora"`)**: saves only the PEFT adapter and hot-swaps it via `load_lora_adapter` on
  `SGLangServer` or `VLLMServer` (plus `reset_prefix_cache` on vLLM).
- **vLLM NCCL (`mode="nccl"`)**: streams full parameter tensors GPU-to-GPU via vLLM's NCCL weight-transfer engine
  through optional `trl.generation.vllm_client.VLLMClient` (requires `trl` + `vllm` and a vLLM server started with
  `--weight-transfer-config '{"backend": "nccl"}'`).

Multi-GPU safe under DDP, FSDP and DeepSpeed: sharded parameters are gathered across ranks when needed, rank 0 writes
the staging directory, each unique server URL is reloaded once, and a `torch.distributed.barrier()` holds sampling
until every server finishes reloading.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
import warnings
from collections.abc import Sequence
from pathlib import Path

import torch

from .backends.http import ServerError
from .backends.sglang import SGLangServer
from .backends.vllm import VLLMServer
from .distributed import dist_info, full_param_tensor, full_params_context, model_input_device, unwrap_model

_MODES = ("auto", "disk", "lora", "nccl")


def _dist_ready() -> bool:
    return (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    )


def _barrier() -> None:
    if _dist_ready():
        torch.distributed.barrier()


def _is_peft_model(model) -> bool:
    return hasattr(unwrap_model(model), "peft_config")


def _estimate_checkpoint_bytes(model, lora: bool) -> int:
    """Rough upper bound on the bytes a staging checkpoint will occupy on disk."""
    unwrapped = unwrap_model(model)
    params = unwrapped.parameters()
    if lora:
        total = sum(p.numel() * p.element_size() for p in params if p.requires_grad)
        return max(total * 3, 64 * 1024 * 1024)  # at least 64 MiB safety margin
    total = sum(p.numel() * p.element_size() for p in params)
    # Two checkpoints overlap briefly during rotation before the previous step folder is removed.
    return max(int(total * 2.5), 256 * 1024 * 1024)


def _default_staging_root(needed_bytes: int = 0) -> tuple[Path, bool]:
    """Create a private staging root, preferring Linux `/dev/shm` RAM disk only when it has enough free space
    (Docker/Kubernetes containers often mount `/dev/shm` at 64 MiB)."""
    shm = Path("/dev/shm")
    base = None
    if shm.is_dir() and os.access(shm, os.W_OK):
        try:
            if shutil.disk_usage(shm).free >= max(needed_bytes, 256 * 1024 * 1024):
                base = str(shm)
        except OSError:
            base = None
    return Path(tempfile.mkdtemp(prefix="nanodistillation-sync-", dir=base)), True


def _extract_state_dict(model, accelerator=None) -> dict[str, torch.Tensor] | None:
    """Gather a full CPU/unsharded state dict when the model is sharded (FSDP/DeepSpeed), or None to let
    `save_pretrained` read directly from the unwrapped model on rank 0."""
    if accelerator is not None:
        state = getattr(accelerator, "state", None)
        if getattr(state, "fsdp_plugin", None) is not None or getattr(state, "deepspeed_plugin", None) is not None:
            return accelerator.get_state_dict(model)
        return None
    with full_params_context(model) as unwrapped:
        has_dtensor = any(hasattr(p, "full_tensor") for p in unwrapped.parameters())
        if not has_dtensor:
            return None
        return {name: full_param_tensor(param).cpu() for name, param in unwrapped.state_dict().items()}


class WeightSync:
    """Synchronizes a student model's weights to one or more `SGLangServer` or `VLLMServer` rollout servers.

    servers: a single `SGLangServer` / `VLLMServer` or a sequence of them.
    mode: `"auto"`, `"disk"`, `"lora"`, or `"nccl"`.
    sync_steps: sync every `sync_steps` optimizer steps when driven via `.step(model, global_step)`.
    staging_dir: optional directory visible to the server(s) for `"disk"` / `"lora"` sync. If omitted, a private
        temporary directory (on `/dev/shm` when available) is created and cleaned up on `.close()`.
    lora_name: adapter name prefix used in `"lora"` mode.
    sync_on_start: when used inside `NanoDistillationTrainer`, also sync once before step 1.
    group_port: TCP port for vLLM's NCCL weight-transfer rendezvous in `"nccl"` mode.
    """

    def __init__(
        self,
        servers: SGLangServer | VLLMServer | Sequence[SGLangServer | VLLMServer],
        *,
        mode: str = "auto",
        sync_steps: int = 1,
        staging_dir: str | os.PathLike | None = None,
        lora_name: str = "nanodistillation_student",
        sync_on_start: bool = False,
        group_port: int = 51216,
        update_kwargs: dict | None = None,
        vllm_client_factory=None,
    ):
        if mode not in _MODES:
            raise ValueError(f"sync mode must be one of {', '.join(_MODES)}, got {mode!r}")
        if sync_steps < 1:
            raise ValueError(f"sync_steps must be >= 1, got {sync_steps}")
        self.servers = [servers] if isinstance(servers, (SGLangServer, VLLMServer)) else list(servers)
        if not self.servers:
            raise ValueError("WeightSync needs at least one SGLangServer or VLLMServer")
        for server in self.servers:
            if not isinstance(server, (SGLangServer, VLLMServer)):
                raise TypeError(f"WeightSync supports SGLangServer and VLLMServer, got {type(server).__name__}")
        self.mode = mode
        self.sync_steps = int(sync_steps)
        self.lora_name = lora_name
        self.sync_on_start = sync_on_start
        self.group_port = int(group_port)
        self.update_kwargs = dict(update_kwargs or {})
        self._vllm_client_factory = vllm_client_factory
        self._user_staging = Path(staging_dir) if staging_dir is not None else None
        self._staging_root: Path | None = None
        self._owns_staging = False
        self._version = 0
        self._prev_stage: Path | None = None
        self._prev_sglang_lora: str | None = None
        self._nccl_clients: dict[str, object] = {}
        self._warned_reset_cache = False
        atexit.register(self.close)

    def _resolve_mode(self, model) -> str:
        if self.mode != "auto":
            return self.mode
        if _is_peft_model(model):
            return "lora"
        if all(isinstance(s, SGLangServer) for s in self.servers):
            return "disk"
        if all(isinstance(s, VLLMServer) for s in self.servers):
            return "nccl"
        raise ValueError(
            "mode='auto' with mixed SGLang and vLLM full-weight servers is ambiguous; pass mode='lora' or separate WeightSync instances"
        )

    def _ensure_staging_root(self, rank: int, needed_bytes: int = 0) -> Path:
        if self._staging_root is None:
            if self._user_staging is not None:
                self._staging_root = self._user_staging
                self._owns_staging = False
                if rank == 0:
                    self._staging_root.mkdir(parents=True, exist_ok=True)
            else:
                if rank == 0:
                    self._staging_root, self._owns_staging = _default_staging_root(needed_bytes)
                else:
                    self._staging_root, self._owns_staging = Path(), False
                if _dist_ready():
                    box = [str(self._staging_root)]
                    torch.distributed.broadcast_object_list(box, src=0)
                    self._staging_root = Path(box[0])
        return self._staging_root

    def _owned_servers(self, rank: int) -> list[SGLangServer | VLLMServer]:
        """Servers this rank is responsible for sending control HTTP calls to (each distinct `base_url` is called once
        across all distributed ranks, supporting both one shared server and per-rank server replicas)."""
        unique_local: dict[str, SGLangServer | VLLMServer] = {}
        for server in self.servers:
            unique_local.setdefault(server.base_url, server)
        if not _dist_ready():
            return list(unique_local.values())
        world_size = torch.distributed.get_world_size()
        gathered: list[list[str]] = [None] * world_size  # type: ignore[list-item]
        torch.distributed.all_gather_object(gathered, list(unique_local.keys()))
        first_owner: dict[str, int] = {}
        for owner_rank, urls in enumerate(gathered):
            for url in urls:
                first_owner.setdefault(url, owner_rank)
        return [server for url, server in unique_local.items() if first_owner[url] == rank]

    def _save_stage(self, model, stage_dir: Path, rank: int, accelerator=None) -> None:
        if accelerator is not None:
            state_dict = _extract_state_dict(model, accelerator)
            if rank == 0:
                stage_dir.mkdir(parents=True, exist_ok=True)
                kwargs: dict = {"safe_serialization": True}
                if state_dict is not None:
                    kwargs["state_dict"] = state_dict
                unwrap_model(model).save_pretrained(str(stage_dir), **kwargs)
            return
        # Enter full_params_context once across all ranks so hand-written FSDP v1 / DeepSpeed ZeRO-3 / FSDP2 loops
        # without `accelerator` materialize full weights in a single collective before rank 0 writes the checkpoint.
        with full_params_context(model) as unwrapped:
            has_dtensor = any(hasattr(p, "full_tensor") for p in unwrapped.parameters())
            state_dict = (
                {name: full_param_tensor(param).cpu() for name, param in unwrapped.state_dict().items()}
                if has_dtensor
                else None
            )
            if rank == 0:
                stage_dir.mkdir(parents=True, exist_ok=True)
                kwargs = {"safe_serialization": True}
                if state_dict is not None:
                    kwargs["state_dict"] = state_dict
                unwrapped.save_pretrained(str(stage_dir), **kwargs)

    def _sync_disk(self, model, rank: int, accelerator=None) -> None:
        for server in self.servers:
            if not isinstance(server, SGLangServer):
                raise NotImplementedError(
                    "mode='disk' uses SGLang's /update_weights_from_disk; for VLLMServer use mode='lora' or mode='nccl'"
                )
        root = self._ensure_staging_root(rank, _estimate_checkpoint_bytes(model, lora=False))
        self._version += 1
        stage_dir = root / f"step_{self._version}"
        self._save_stage(model, stage_dir, rank, accelerator)
        _barrier()

        for server in self._owned_servers(rank):
            assert isinstance(server, SGLangServer)
            server.update_weights_from_disk(str(stage_dir), **self.update_kwargs)
        _barrier()

        if rank == 0 and self._prev_stage is not None and self._prev_stage != stage_dir:
            shutil.rmtree(self._prev_stage, ignore_errors=True)
        self._prev_stage = stage_dir

    def _sync_lora(self, model, rank: int, accelerator=None) -> None:
        root = self._ensure_staging_root(rank, _estimate_checkpoint_bytes(model, lora=True))
        self._version += 1
        stage_dir = root / f"lora_{self._version}"
        self._save_stage(model, stage_dir, rank, accelerator)
        _barrier()

        sglang_name = f"{self.lora_name}_v{self._version}"
        for server in self._owned_servers(rank):
            if isinstance(server, SGLangServer):
                server.load_lora_adapter(sglang_name, str(stage_dir))
                if self._prev_sglang_lora is not None:
                    server.unload_lora_adapter(self._prev_sglang_lora)
            else:
                server.load_lora_adapter(self.lora_name, str(stage_dir), load_inplace=True)
                try:
                    server.reset_prefix_cache()
                except ServerError as error:
                    if "answered 404" not in str(error) and "answered 405" not in str(error):
                        raise
                    if not self._warned_reset_cache:
                        self._warned_reset_cache = True
                        warnings.warn(
                            f"vLLM server {server.base_url} has no /reset_prefix_cache route (set "
                            f"VLLM_SERVER_DEV_MODE=1 on the server if you want prefix cache resets): {error}",
                            RuntimeWarning,
                            stacklevel=2,
                        )
        _barrier()

        # Update every rank's client routing so subsequent sample() calls use the freshly loaded adapter.
        for server in self.servers:
            if isinstance(server, SGLangServer):
                server.lora_path = sglang_name
            else:
                server._model = self.lora_name

        if rank == 0 and self._prev_stage is not None and self._prev_stage != stage_dir:
            shutil.rmtree(self._prev_stage, ignore_errors=True)
        self._prev_stage = stage_dir
        self._prev_sglang_lora = sglang_name

    def _get_nccl_client(self, server: VLLMServer, device: torch.device):
        client = self._nccl_clients.get(server.base_url)
        if client is not None:
            return client
        if self._vllm_client_factory is not None:
            client = self._vllm_client_factory(server.base_url, self.group_port)
        else:
            try:
                from trl.generation.vllm_client import VLLMClient
            except ImportError as error:
                raise ImportError(
                    "mode='nccl' for VLLMServer needs TRL and vLLM installed (`pip install \"nanodistillation[trl]\" vllm`), "
                    "or use mode='lora' for LoRA adapters / SGLangServer with mode='disk'"
                ) from error
            client = VLLMClient(base_url=server.base_url, group_port=self.group_port)
        client.init_communicator(device=device)
        self._nccl_clients[server.base_url] = client
        return client

    def _sync_nccl(self, model, rank: int, accelerator=None) -> None:
        for server in self.servers:
            if not isinstance(server, VLLMServer):
                raise NotImplementedError(
                    "mode='nccl' is for VLLMServer (vLLM's NCCL weight-transfer engine); for SGLangServer use mode='disk' or mode='lora'"
                )
        state_dict = _extract_state_dict(model, accelerator)
        owned = self._owned_servers(rank)
        if state_dict is not None:
            if owned:
                if not state_dict:
                    raise RuntimeError(
                        "FSDP FULL_STATE_DICT materializes weights on rank 0 only; pass all vLLM NCCL servers to "
                        "WeightSync on rank 0 (or use a single shared server URL)"
                    )
                device = model_input_device(model)
                for server in owned:
                    assert isinstance(server, VLLMServer)
                    client = self._get_nccl_client(server, device)
                    with client.weight_update():
                        for name, tensor in state_dict.items():
                            client.update_named_param(name, tensor.to(device))
                    client.reset_prefix_cache()
        else:
            with full_params_context(model) as unwrapped:
                if owned:
                    device = model_input_device(unwrapped)
                    for server in owned:
                        assert isinstance(server, VLLMServer)
                        client = self._get_nccl_client(server, device)
                        with client.weight_update():
                            for name, param in unwrapped.named_parameters():
                                client.update_named_param(name, full_param_tensor(param).to(device))
                        client.reset_prefix_cache()
        self._version += 1
        _barrier()

    def sync(self, model, *, accelerator=None) -> str:
        """Push `model`'s current weights to every configured server. Returns the mode used (`disk`, `lora` or `nccl`)."""
        rank, _, _ = dist_info()
        resolved = self._resolve_mode(model)
        if resolved == "disk":
            self._sync_disk(model, rank, accelerator)
        elif resolved == "lora":
            self._sync_lora(model, rank, accelerator)
        else:
            self._sync_nccl(model, rank, accelerator)
        return resolved

    def step(self, model, global_step: int, *, accelerator=None) -> bool:
        """Call after an optimizer step. Syncs when `global_step` is a multiple of `sync_steps`."""
        if global_step <= 0 or global_step % self.sync_steps != 0:
            return False
        self.sync(model, accelerator=accelerator)
        return True

    def close(self) -> None:
        """Remove any temporary staging directory created by this object and close NCCL communicators."""
        atexit.unregister(self.close)
        for client in self._nccl_clients.values():
            close = getattr(client, "close_communicator", None)
            if callable(close):
                close()
        self._nccl_clients.clear()
        if self._owns_staging and self._staging_root is not None:
            shutil.rmtree(self._staging_root, ignore_errors=True)
            self._staging_root = None
            self._owns_staging = False
            self._prev_stage = None

    def __enter__(self) -> WeightSync:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def sync_weights(
    model,
    servers: SGLangServer | VLLMServer | Sequence[SGLangServer | VLLMServer],
    *,
    mode: str = "auto",
    staging_dir: str | os.PathLike | None = None,
    lora_name: str = "nanodistillation_student",
    accelerator=None,
    **kwargs,
) -> str:
    """One-shot weight sync from `model` to one or more served rollout servers (`SGLangServer` or `VLLMServer`).

    For a training loop, prefer a persistent `WeightSync` (or `NanoDistillationTrainer(..., sync_sampler_steps=1)`) so
    staging directories and NCCL communicators are reused across steps.
    """
    with WeightSync(servers, mode=mode, staging_dir=staging_dir, lora_name=lora_name, **kwargs) as syncer:
        return syncer.sync(model, accelerator=accelerator)
