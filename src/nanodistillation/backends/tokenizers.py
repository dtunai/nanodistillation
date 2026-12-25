"""The check that a served model and the student share one tokenizer."""

from __future__ import annotations

PROBES = (
    "Hello, world!",
    " The quick brown fox, 1234567890.",
    "def f(x):\n    return x ** 2\n",
    "naïve café, 東京, Привет, 🙂",
    "<think>\n\n</think>",
)


def check_tokenizer(server, tokenizer, texts=None) -> None:
    """Raise `ValueError` when a served model turns text into other token ids than `tokenizer` does.

    Teacher and student exchange token ids, so with two tokenizers a teacher scores other text than the student wrote,
    and nothing else would say so. The texts compared are a few fixed strings and the tokenizer's special tokens, or
    `texts`. Equal ids on them are evidence of one tokenizer, not proof. `server` is anything with `tokenize(text)`.
    """
    probes = list(dict.fromkeys(t for t in ([*PROBES, *tokenizer.all_special_tokens] if texts is None else texts) if t))
    for text in probes:
        ours, theirs = list(tokenizer(text, add_special_tokens=False)["input_ids"]), server.tokenize(text)
        if ours != theirs:
            raise ValueError(
                f"the served model and the student's tokenizer disagree on {text!r}: {theirs[:12]} against {ours[:12]}; token-level distillation needs one tokenizer"
            )
