"""A model behind an SGLang server, through its native `/generate` endpoint.

Request fields are those of SGLang's `GenerateReqInput` (documentation page "Sampling Parameters" and
`io_struct.py` on the main branch, read 24 December 2026): `input_ids`, `sampling_params`, `return_logprob`,
`logprob_start_len`, `top_logprobs_num` and `token_ids_logprob_rows`. The answer carries the generated ids in a
top-level `output_ids` and the log-probabilities in `meta_info` as `(logprob, token_id, text)` entries:
`output_token_logprobs`, `input_token_logprobs`, `input_top_logprobs` and `input_token_ids_logprobs`.

Scoring sends prompt plus completion with `max_new_tokens=0` and `logprob_start_len=len(prompt) - 1`. The first
reported position has no predecessor in the scored range, so this client reads the last `len(completion)` entries.

`token_ids_logprob_rows` gives one list of token ids per scored position. That lets a served teacher be projected onto
the student's own top-k tokens, which a vLLM teacher cannot do. SGLang takes it for one sequence per request.

Prompt positions are scored at temperature 1 whatever the request says, so `score` refuses any other temperature.
For sampled tokens SGLang reports the log-probability after the temperature (and before top-k and top-p), unless the
server runs with the environment variable `SGLANG_RETURN_ORIGINAL_LOGPROB=1`, which makes it report the model's own.
Say so with `original_logprobs=True`, so that the samples carry the right label.

`update_weights_from_disk` is an admin route: SGLang answers it only when the server has `SGLANG_ADMIN_API_KEY` set
and the request carries that key, which is `admin_api_key` here.

The tests run this client against the fake server in `nanodistillation.testing`, which follows the shapes above.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

from ..signals import TeacherSignal
from .http import post_control, post_json
from .protocols import Rollouts


def _value(entry):
    """An entry is `(logprob, token_id, text)`; a missing one is None."""
    if entry is None or entry[0] is None:
        return -math.inf
    return -math.inf if isinstance(entry[0], float) and math.isnan(entry[0]) else float(entry[0])


class SGLangServer:
    capabilities = frozenset({"sample", "score", "top_k", "candidates", "rollout_logprobs"})

    def __init__(
        self,
        base_url: str,
        timeout: float = 240.0,
        api_key: str | None = None,
        max_concurrent_requests: int = 8,
        lora_path: str | None = None,
        original_logprobs: bool = False,
        admin_api_key: str | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.admin_headers = {"Authorization": f"Bearer {admin_api_key}"} if admin_api_key else self.headers
        self.original_logprobs = original_logprobs
        self.max_concurrent_requests = max_concurrent_requests
        self.lora_path = lora_path

    def _generate(self, payload: dict):
        if self.lora_path:
            payload = {**payload, "lora_path": self.lora_path}
        return post_json(f"{self.base_url}/generate", payload, self.timeout, self.headers)

    def _map(self, function, items):
        with ThreadPoolExecutor(max_workers=max(1, min(self.max_concurrent_requests, len(items)))) as pool:
            return list(pool.map(function, items))

    def sample(
        self, prompt_ids, *, max_new_tokens=128, temperature=1.0, top_p=1.0, top_k=0, stop_token_ids=None
    ) -> Rollouts:
        params = {"max_new_tokens": max_new_tokens, "temperature": temperature, "top_p": top_p}
        if top_k:
            params["top_k"] = top_k
        if stop_token_ids:
            params["stop_token_ids"] = list(stop_token_ids)

        def send(prompt):
            return self._generate({"input_ids": list(prompt), "sampling_params": params, "return_logprob": True})

        answers = self._map(send, list(prompt_ids))
        completions = [list(a["output_ids"]) for a in answers]
        logprobs = []
        for answer, completion in zip(answers, completions, strict=True):
            reported = (answer.get("meta_info") or {}).get("output_token_logprobs")
            logprobs.append(None if reported is None else [_value(e) for e in reported][: len(completion)])
        return Rollouts(
            [list(p) for p in prompt_ids],
            completions,
            None if any(lp is None for lp in logprobs) else logprobs,
            logprobs_are_raw=self.original_logprobs,
        )

    def score(
        self, prompt_ids, completion_ids, *, top_k=0, candidate_ids=None, dense=False, temperature=1.0
    ) -> TeacherSignal:
        if dense:
            raise NotImplementedError("an SGLang server returns log-probabilities of chosen tokens, not full logits")
        if temperature != 1.0:
            raise NotImplementedError(
                "an SGLang server reports prompt log-probabilities at temperature 1 only; use an objective at temperature 1, or a teacher in this process"
            )

        def send(index):
            prompt, completion = list(prompt_ids[index]), list(completion_ids[index])
            if not prompt:
                raise ValueError("a prompt needs at least one token")
            payload = {
                "input_ids": prompt + completion,
                "sampling_params": {"max_new_tokens": 0},
                "return_logprob": True,
                "logprob_start_len": len(prompt) - 1,
            }
            if top_k:
                payload["top_logprobs_num"] = int(top_k)
            if candidate_ids is not None:
                payload["token_ids_logprob_rows"] = [list(row) for row in candidate_ids[index]]
            meta = self._generate(payload)["meta_info"]
            n = len(completion)
            actual = [_value(e) for e in (meta.get("input_token_logprobs") or [])[-n:]] if n else []
            ids, lps = [[] for _ in range(n)], [[] for _ in range(n)]
            for key in ("input_top_logprobs", "input_token_ids_logprobs"):
                rows = (meta.get(key) or [])[-n:] if n else []
                for t, row in enumerate(rows):
                    for entry in row or []:
                        if entry is None or entry[1] is None:
                            continue
                        token = int(entry[1])
                        if token not in ids[t]:
                            ids[t].append(token)
                            lps[t].append(_value(entry))
            return ids, lps, actual

        results = self._map(send, list(range(len(prompt_ids))))
        return TeacherSignal.from_lists([r[0] for r in results], [r[1] for r in results], [r[2] for r in results])

    def tokenize(self, text: str) -> list[int]:
        """The server's token ids for a text, without added special tokens: SGLang's native `/tokenize`."""
        return [
            int(t)
            for t in post_json(
                f"{self.base_url}/tokenize", {"prompt": text, "add_special_tokens": False}, self.timeout, self.headers
            )["tokens"]
        ]

    def update_weights_from_disk(self, model_path: str, **extra) -> dict:
        """Ask the server to reload weights of the same architecture from a path it can read. Fields as in SGLang's
        `UpdateWeightFromDiskReqInput`. Sent with the admin key."""
        return post_control(
            f"{self.base_url}/update_weights_from_disk",
            {"model_path": model_path, **extra},
            self.timeout,
            self.admin_headers,
        )

    def load_lora_adapter(self, lora_name: str, lora_path: str) -> dict:
        """Load a LoRA adapter from `lora_path` under `lora_name` (SGLang's `/load_lora_adapter`)."""
        return post_control(
            f"{self.base_url}/load_lora_adapter",
            {"lora_name": lora_name, "lora_path": lora_path},
            self.timeout,
            self.headers,
        )

    def unload_lora_adapter(self, lora_name: str) -> dict:
        """Unload a previously loaded LoRA adapter (SGLang's `/unload_lora_adapter`)."""
        return post_control(
            f"{self.base_url}/unload_lora_adapter",
            {"lora_name": lora_name},
            self.timeout,
            self.headers,
        )

    def flush_cache(self) -> dict:
        """Flush SGLang's RadixAttention KV cache (SGLang's `/flush_cache`)."""
        return post_control(f"{self.base_url}/flush_cache", {}, self.timeout, self.headers)
