"""Several teachers for one batch: each row goes to exactly one of them."""

from __future__ import annotations

import torch

from ..signals import TeacherSignal


def merge_signals(parts: list[tuple[list[int], TeacherSignal]], size: int) -> TeacherSignal:
    """Put signals for disjoint groups of rows back into batch order."""
    T = max(signal.mask.shape[1] for _, signal in parts)
    K = max((signal.token_ids.shape[2] for _, signal in parts if signal.token_ids is not None), default=0)
    actual = torch.full((size, T), float("-inf"))
    mask = torch.zeros((size, T), dtype=torch.bool)
    ids = torch.full((size, T, K), -1, dtype=torch.long) if K else None
    lps = torch.full((size, T, K), float("-inf")) if K else None
    for rows, signal in parts:
        index = torch.tensor(rows)
        t = signal.mask.shape[1]
        actual[index, :t] = signal.actual_logprobs.detach().cpu().float()
        mask[index, :t] = signal.mask.detach().cpu()
        if K and signal.token_ids is not None:
            k = signal.token_ids.shape[2]
            ids[index, :t, :k] = signal.token_ids.detach().cpu()
            lps[index, :t, :k] = signal.logprobs.detach().cpu().float()
    return TeacherSignal(actual, mask, ids, lps, None)


class Router:
    """Several teachers, one per row: each rollout is scored by exactly one teacher, chosen by a key in the row
    (multi-teacher on-policy distillation). Teachers are never averaged.

    A row whose key is missing, or names no teacher, goes to the default teacher: the one named by `default`, or the
    one registered as "default". That is the rule of Miles' `--opd-teacher-urls`. Without a default it is an error.
    """

    def __init__(self, teachers: dict, key: str = "teacher_id", default: str | None = None):
        self.teachers, self.key = dict(teachers), key
        self.default = default if default is not None else ("default" if "default" in self.teachers else None)
        if self.default is not None and self.default not in self.teachers:
            raise KeyError(f"the default teacher {self.default!r} is not one of {sorted(self.teachers)}")
        shared = None
        for teacher in self.teachers.values():
            caps = set(getattr(teacher, "capabilities", ()))
            shared = caps if shared is None else shared & caps
        self.capabilities = frozenset((shared or set()) - {"dense"})

    def route(self, rows: list[dict]) -> list[str]:
        names = []
        for row in rows:
            name = row.get(self.key)
            if name not in self.teachers:
                if self.default is None:
                    raise KeyError(
                        f"row asks for teacher {name!r}; known teachers: {sorted(self.teachers)}, and none is the default"
                    )
                name = self.default
            names.append(name)
        return names

    def score_rows(self, rows: list[dict], prompt_ids, completion_ids, **kwargs) -> TeacherSignal:
        names = self.route(rows)
        candidate_ids = kwargs.pop("candidate_ids", None)
        parts = []
        for name in dict.fromkeys(names):
            index = [i for i, n in enumerate(names) if n == name]
            extra = {} if candidate_ids is None else {"candidate_ids": [candidate_ids[i] for i in index]}
            signal = self.teachers[name].score(
                [prompt_ids[i] for i in index], [completion_ids[i] for i in index], **kwargs, **extra
            )
            parts.append((index, signal))
        return merge_signals(parts, len(rows))
