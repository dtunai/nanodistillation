"""A model behind a vLLM server, through its OpenAI-compatible completions endpoint.

Scoring follows what Hugging Face TRL does for a served teacher (`VLLMClient.get_sequence_logprobs`, TRL 1.20): the
whole sequence, prompt plus completion, is sent as token ids with `prompt_logprobs=k` and `max_tokens=1`, and the
answer's `prompt_logprobs` gives, for every position, the top-k tokens and the realized token. Start the teacher with
`--max-logprobs k` for k above the server's default cap of 20.

Prompt positions do not pass through vLLM's sampling processors, so their log-probabilities are the model's own at
temperature 1 whatever the request's temperature and the server's `--logprobs-mode` are (vLLM's documentation of that
option says so). A teacher behind vLLM therefore scores at temperature 1 only, and `score` refuses any other.

For sampled tokens the server's `--logprobs-mode` does matter: `raw_logprobs`, its default, reports the model's own
log-probabilities, `processed_logprobs` those after temperature, top-k and top-p. Say which one the server runs with
in `logprobs_mode`, so that the samples carry the right label.

vLLM cannot score tokens that the caller names at prompt positions: its `logprob_token_ids` applies to generated
positions only. Objectives on the student's support therefore need the SGLang backend or a local teacher.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

from ..signals import TeacherSignal
from .http import ServerError, get_json, post_control, post_json
from .protocols import Rollouts


def _logprob(value) -> float:
    return -math.inf if value is None or (isinstance(value, float) and math.isnan(value)) else float(value)


class VLLMServer:
    capabilities = frozenset({"sample", "score", "top_k", "rollout_logprobs"})

    def __init__(
        self,
        base_url: str,
        model: str | None = None,
        timeout: float = 240.0,
        api_key: str | None = None,
        max_concurrent_requests: int = 8,
        logprobs_mode: str = "raw_logprobs",
    ):
        if logprobs_mode not in {"raw_logprobs", "processed_logprobs"}:
            raise ValueError(
                f"logprobs_mode is 'raw_logprobs' or 'processed_logprobs', got {logprobs_mode!r}; a server that reports logits cannot be used"
            )
        self.logprobs_mode = logprobs_mode
        self.base_url = base_url.rstrip("/")
        self._model = model
        self.timeout = timeout
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.max_concurrent_requests = max_concurrent_requests

    @property
    def model(self) -> str:
        if self._model is None:
            self._model = get_json(f"{self.base_url}/v1/models", headers=self.headers)["data"][0]["id"]
        return self._model

    def tokenize(self, text: str) -> list[int]:
        """The server's token ids for a text, without added special tokens: vLLM's `/tokenize`. The fields are those
        of `TokenizeCompletionRequest` and `TokenizeResponse` in vLLM's API reference."""
        payload = {"model": self.model, "prompt": text, "add_special_tokens": False}
        return [int(t) for t in post_json(f"{self.base_url}/tokenize", payload, self.timeout, self.headers)["tokens"]]

    def sample(
        self, prompt_ids, *, max_new_tokens=128, temperature=1.0, top_p=1.0, top_k=0, stop_token_ids=None
    ) -> Rollouts:
        def send(prompt):
            payload = {
                "model": self.model,
                "prompt": prompt,
                "max_tokens": max_new_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "n": 1,
                "logprobs": 1,
                "return_token_ids": True,
                "return_tokens_as_token_ids": True,
            }
            if top_k:
                payload["top_k"] = top_k
            if stop_token_ids:
                payload["stop_token_ids"] = list(stop_token_ids)
            return post_json(f"{self.base_url}/v1/completions", payload, self.timeout, self.headers)["choices"][0]

        with ThreadPoolExecutor(max_workers=max(1, min(self.max_concurrent_requests, len(prompt_ids)))) as pool:
            choices = list(pool.map(send, prompt_ids))
        completions, logprobs = [], []
        for choice in choices:
            completions.append(list(choice["token_ids"]))
            reported = (choice.get("logprobs") or {}).get("token_logprobs")
            logprobs.append(None if reported is None else [float("nan") if v is None else float(v) for v in reported])
        return Rollouts(
            [list(p) for p in prompt_ids],
            completions,
            None if any(lp is None for lp in logprobs) else logprobs,
            logprobs_are_raw=self.logprobs_mode == "raw_logprobs",
        )

    def score(
        self, prompt_ids, completion_ids, *, top_k=0, candidate_ids=None, dense=False, temperature=1.0
    ) -> TeacherSignal:
        if dense:
            raise NotImplementedError("a vLLM server returns top-k log-probabilities, not full logits")
        if candidate_ids is not None:
            raise NotImplementedError(
                "vLLM cannot score caller-named tokens at prompt positions; use SGLangServer or a local teacher"
            )
        if temperature != 1.0:
            raise NotImplementedError(
                "a vLLM server reports prompt log-probabilities at temperature 1 only; use an objective at temperature 1, or a teacher in this process"
            )
        k = max(int(top_k), 1)
        sequences = [list(p) + list(c) for p, c in zip(prompt_ids, completion_ids, strict=True)]
        payload = {"model": self.model, "prompt": sequences, "max_tokens": 1, "prompt_logprobs": k}
        choices = post_json(f"{self.base_url}/v1/completions", payload, self.timeout, self.headers)["choices"]
        if len(choices) != len(sequences):
            raise ServerError(f"the server answered {len(choices)} choices for {len(sequences)} sequences")
        choices = sorted(choices, key=lambda choice: choice.get("index", 0))  # one choice per prompt, in prompt order
        ids, lps, actual = [], [], []
        for choice, sequence, prompt in zip(choices, sequences, prompt_ids, strict=True):
            seq_ids, seq_lps, seq_actual = [], [], []
            reported = choice["prompt_logprobs"]
            for position in range(len(prompt), len(sequence)):
                entry = (reported[position] if position < len(reported) else None) or {}
                items = sorted(entry.items(), key=lambda item: 0 if item[1].get("rank") is None else item[1]["rank"])[
                    :k
                ]
                seq_ids.append([int(token) for token, _ in items])
                seq_lps.append([_logprob(item.get("logprob")) for _, item in items])
                real = entry.get(str(sequence[position]))
                seq_actual.append(-math.inf if real is None else _logprob(real.get("logprob")))
            ids.append(seq_ids), lps.append(seq_lps), actual.append(seq_actual)
        return TeacherSignal.from_lists(ids, lps, actual)

    def load_lora_adapter(self, lora_name: str, lora_path: str, *, load_inplace: bool = True) -> dict:
        """Load or replace a LoRA adapter at runtime (vLLM's `/v1/load_lora_adapter`; requires
        `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` and `--enable-lora` on the server)."""
        payload: dict = {"lora_name": lora_name, "lora_path": lora_path}
        if load_inplace:
            payload["load_inplace"] = True
        return post_control(f"{self.base_url}/v1/load_lora_adapter", payload, self.timeout, self.headers)

    def unload_lora_adapter(self, lora_name: str) -> dict:
        """Unload a previously loaded LoRA adapter (vLLM's `/v1/unload_lora_adapter`)."""
        return post_control(
            f"{self.base_url}/v1/unload_lora_adapter", {"lora_name": lora_name}, self.timeout, self.headers
        )

    def reset_prefix_cache(self) -> dict:
        """Reset vLLM's automatic prefix cache after weights change (vLLM's `/reset_prefix_cache`)."""
        return post_control(f"{self.base_url}/reset_prefix_cache", {}, self.timeout, self.headers)
