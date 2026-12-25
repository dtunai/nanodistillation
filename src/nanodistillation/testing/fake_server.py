"""A small HTTP server that answers, from a model in this process, the parts of vLLM's and SGLang's APIs this library
uses. It exists for tests and for trying a method on a laptop. It is not a server to deploy, and it is only as right as
the documented request and response shapes it was written from.

It follows the real servers in what their numbers mean, not only in their shapes. Log-probabilities at prompt
positions are at temperature 1 whatever the request says, on both. For sampled tokens vLLM reports the model's own
log-probabilities (`--logprobs-mode raw_logprobs`, its default) and SGLang those after the temperature, unless it runs
with `SGLANG_RETURN_ORIGINAL_LOGPROB=1`; `vllm_logprobs_mode` and `sglang_original_logprobs` choose the other behaviour.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

from ..backends.local import LocalModel, eval_mode


class FakeServer:
    def __init__(
        self,
        model,
        pad_token_id: int,
        eos_token_id: int | None = None,
        name: str = "fake-model",
        host: str = "127.0.0.1",
        port: int = 0,
        tokenizer=None,
        vllm_logprobs_mode: str = "raw_logprobs",
        sglang_original_logprobs: bool = False,
    ):
        self.local = LocalModel(model, pad_token_id, eos_token_id)
        self.vllm_local = LocalModel(
            model, pad_token_id, eos_token_id, "raw" if vllm_logprobs_mode == "raw_logprobs" else "processed"
        )
        self.sglang_original_logprobs = sglang_original_logprobs
        self.name, self.tokenizer = name, tokenizer  # with a tokenizer the server also answers `/tokenize`
        self.requests: list[tuple[str, dict]] = []
        self.loaded_loras: dict[str, str] = {}
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code: int, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/v1/models":
                    return self._send(200, {"object": "list", "data": [{"id": outer.name, "object": "model"}]})
                return self._send(404, {"error": f"no route {self.path}"})

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
                outer.requests.append((self.path, payload))
                try:
                    with outer._lock:
                        if self.path == "/v1/completions":
                            return self._send(200, outer._vllm_completions(payload))
                        if self.path == "/generate":
                            return self._send(200, outer._sglang_generate(payload))
                        if self.path == "/tokenize" and outer.tokenizer is not None:
                            tokens = outer.tokenizer(
                                payload["prompt"], add_special_tokens=bool(payload.get("add_special_tokens", True))
                            )["input_ids"]
                            return self._send(
                                200,
                                {
                                    "tokens": tokens,
                                    "count": len(tokens),
                                    "max_model_len": getattr(outer.local.model.config, "max_position_embeddings", 0),
                                },
                            )
                        if self.path == "/update_weights_from_disk":
                            reloaded = outer._reload_from_disk(payload.get("model_path"))
                            return self._send(
                                200,
                                {
                                    "success": True,
                                    "message": "reloaded from disk" if reloaded else "accepted by the fake server",
                                },
                            )
                        if self.path in ("/load_lora_adapter", "/v1/load_lora_adapter"):
                            outer.loaded_loras[payload["lora_name"]] = payload["lora_path"]
                            return self._send(200, {"success": True, "message": "accepted by the fake server"})
                        if self.path in ("/unload_lora_adapter", "/v1/unload_lora_adapter"):
                            outer.loaded_loras.pop(payload["lora_name"], None)
                            return self._send(200, {"success": True, "message": "accepted by the fake server"})
                        if self.path in ("/flush_cache", "/reset_prefix_cache"):
                            return self._send(200, {"success": True})
                except ValueError as error:
                    return self._send(400, {"error": str(error)})
                except Exception as error:  # a fake server should say what went wrong instead of dropping the line
                    return self._send(500, {"error": f"{type(error).__name__}: {error}"})
                return self._send(404, {"error": f"no route {self.path}"})

        class Server(ThreadingHTTPServer):
            request_queue_size = 256
            daemon_threads = True

        self._httpd = Server((host, port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> FakeServer:
        self._thread.start()
        return self

    def stop(self):
        self._httpd.shutdown()
        self._httpd.server_close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    def _reload_from_disk(self, model_path: str | None) -> bool:
        """When `model_path` is a saved HF directory, load its weights into the served model so weight-sync tests
        exercise real parameter updates."""
        if not model_path:
            return False
        directory = Path(model_path)
        if not directory.is_dir():
            return False
        safetensors = directory / "model.safetensors"
        bin_file = directory / "pytorch_model.bin"
        if safetensors.is_file():
            from safetensors.torch import load_file

            state = load_file(str(safetensors), device="cpu")
        elif bin_file.is_file():
            state = torch.load(str(bin_file), map_location="cpu", weights_only=True)
        else:
            return False
        # Re-tie weights when a checkpoint saved tied embeddings once (e.g., lm_head.weight tied to wte.weight).
        self.local.model.load_state_dict(state, strict=False)
        if hasattr(self.local.model, "tie_weights"):
            self.local.model.tie_weights()
        return True

    @torch.no_grad()
    def _position_logprobs(self, sequence: list[int], temperature: float = 1.0) -> torch.Tensor:
        """`[len(sequence), V]`: row i is the distribution over token i given the tokens before it (row 0 unused)."""
        model = self.local.model
        device = next(model.parameters()).device
        with eval_mode(model):
            ids = torch.tensor([sequence], device=device)
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0].float() / temperature
        logp = torch.log_softmax(logits, dim=-1)
        return torch.cat([torch.zeros_like(logp[:1]), logp[:-1]], dim=0)

    def _vllm_completions(self, payload: dict) -> dict:
        prompt = payload["prompt"]
        prompts = prompt if prompt and isinstance(prompt[0], list) else [prompt]
        choices = []
        for index, ids in enumerate(prompts):
            choice = {"index": index, "text": "", "finish_reason": "length"}
            k = payload.get("prompt_logprobs")
            if k is not None:
                logp = self._position_logprobs(ids)  # prompt positions pass through no sampling processor
                entries = [None]
                for i in range(1, len(ids)):
                    order = torch.argsort(logp[i], descending=True)
                    entry = {
                        str(int(t)): {"logprob": float(logp[i, t]), "rank": rank + 1, "decoded_token": ""}
                        for rank, t in enumerate(order[:k])
                    }
                    if str(ids[i]) not in entry:
                        entry[str(ids[i])] = {
                            "logprob": float(logp[i, ids[i]]),
                            "rank": int((order == ids[i]).nonzero()[0, 0]) + 1,
                            "decoded_token": "",
                        }
                    entries.append(entry)
                choice["prompt_logprobs"] = entries
            rollout = self.vllm_local.sample(
                [ids],
                max_new_tokens=int(payload.get("max_tokens") or 16),
                temperature=float(payload.get("temperature") or 1.0),
                top_p=float(payload.get("top_p") or 1.0),
                top_k=int(payload.get("top_k") or 0),
                stop_token_ids=payload.get("stop_token_ids"),
            )
            if payload.get("return_token_ids"):
                choice["token_ids"] = rollout.completion_ids[0]
                choice["prompt_token_ids"] = ids
            if payload.get("logprobs") is not None:
                tokens = [f"token_id:{t}" for t in rollout.completion_ids[0]]
                choice["logprobs"] = {
                    "tokens": tokens,
                    "token_logprobs": rollout.logprobs[0],
                    "top_logprobs": [{tok: lp} for tok, lp in zip(tokens, rollout.logprobs[0], strict=True)],
                    "text_offset": [0] * len(tokens),
                }
            choices.append(choice)
        return {"id": "cmpl-fake", "object": "text_completion", "model": self.name, "choices": choices}

    def _sglang_generate(self, payload: dict):
        input_ids = payload["input_ids"]
        batch = bool(input_ids) and isinstance(input_ids[0], list)
        rows = payload.get("token_ids_logprob_rows")
        if rows is not None and batch:
            raise ValueError("token_ids_logprob_rows scores one input_ids sequence per request.")
        params = payload.get("sampling_params") or {}
        max_new = int(params.get("max_new_tokens", 128))
        if rows is not None and max_new != 0:
            raise ValueError("token_ids_logprob_rows requires max_new_tokens=0.")
        answers = []
        for ids in input_ids if batch else [input_ids]:
            meta = {
                "id": "fake",
                "finish_reason": {"type": "length"},
                "prompt_tokens": len(ids),
                "completion_tokens": 0,
            }
            output_ids: list[int] = []
            if max_new > 0:
                temperature = float(params.get("temperature", 1.0))
                rollout = self.local.sample(
                    [ids],
                    max_new_tokens=max_new,
                    temperature=temperature,
                    top_p=float(params.get("top_p", 1.0)),
                    top_k=int(params.get("top_k", 0) or 0),
                    stop_token_ids=params.get("stop_token_ids"),
                )
                output_ids = rollout.completion_ids[0]
                meta["completion_tokens"] = len(output_ids)
                if payload.get("return_logprob"):
                    reported = rollout.logprobs[0]  # the model's own
                    if not self.sglang_original_logprobs:  # after the temperature, before top-k and top-p
                        logp = self._position_logprobs(ids + output_ids, temperature)
                        reported = [float(logp[len(ids) + j, t]) for j, t in enumerate(output_ids)]
                    meta["output_token_logprobs"] = [[lp, t, None] for lp, t in zip(reported, output_ids, strict=True)]
            start = payload.get("logprob_start_len", -1)
            start = -1 if start is None else int(start)
            if payload.get("return_logprob") and start >= 0:
                logp = self._position_logprobs(ids)
                scored = list(range(start, len(ids)))
                meta["input_token_logprobs"] = [
                    [None if i == start else float(logp[i, ids[i]]), ids[i], None] for i in scored
                ]
                k = int(payload.get("top_logprobs_num") or 0)
                if k:
                    tops = [None]
                    for i in scored[1:]:
                        values, tokens = torch.topk(logp[i], k)
                        tops.append([[float(v), int(t), None] for v, t in zip(values, tokens, strict=True)])
                    meta["input_top_logprobs"] = tops
                if rows is not None:
                    if len(rows) != len(ids) - start - 1:
                        raise ValueError(f"token_ids_logprob_rows needs {len(ids) - start - 1} lists, got {len(rows)}.")
                    meta["input_token_ids_logprobs"] = [None] + [
                        [[float(logp[i, t]), int(t), None] for t in row] if row else None
                        for i, row in zip(scored[1:], rows, strict=True)
                    ]
            answers.append({"text": "", "output_ids": output_ids, "meta_info": meta})
        return answers if batch else answers[0]
