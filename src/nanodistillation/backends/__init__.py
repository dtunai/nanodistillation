"""Where a model runs: in this process (`LocalModel`), behind vLLM (`VLLMServer`) or behind SGLang (`SGLangServer`).

`protocols` states what a backend gives (`Sampler`, `Scorer`, `Rollouts`), `http` is the JSON transport of the served
ones, and `tokenizers` checks that a served model has the student's tokenizer.
"""

from .http import ServerError
from .local import LocalModel, completion_logits, pad_sequences
from .protocols import Rollouts, Sampler, Scorer
from .sglang import SGLangServer
from .tokenizers import check_tokenizer
from .vllm import VLLMServer

__all__ = [
    "LocalModel",
    "Rollouts",
    "SGLangServer",
    "Sampler",
    "Scorer",
    "ServerError",
    "VLLMServer",
    "check_tokenizer",
    "completion_logits",
    "pad_sequences",
]
