"""Objectives: how far the student is from the teacher at each completion token.

The functions keep the conventions of Hugging Face TRL (its `DistillationTrainer` and the helpers of its SDFT and SDPO
trainers), so that a number computed here means the same as there:

- `alpha = 0.0` is forward KL, KL(teacher || student); `alpha = 1.0` is reverse KL, KL(student || teacher); values in
  between are the generalized Jensen-Shannon divergence against the mixture `(1 - alpha) * student + alpha * teacher`.
- A top-k support either gets a tail bucket holding the left-over mass, or is renormalized.
- The sampled-token loss is the reverse KL estimated on the token the student realized.

Every function returns a loss per completion token, shape `[B, T]`, and leaves masking and averaging to `reduce`.

What runs over the whole vocabulary goes through `nanodistillation.kernels`: the divergence of the `full_logits` mode,
and the student's log-probabilities at a few tokens for the other modes. Those are C and CUDA kernels with PyTorch as
the fallback, and `divergence` below is the PyTorch code they must equal. `temperature` divides the logits.

The package is four modules: `divergences` (the divergence itself), `losses` (the four per-token losses), `weighting`
(position weights, the importance ratio, the reduction) and `objective` (`Objective`, which picks among them).
"""

from .divergences import add_tail_bucket, divergence, support_divergence
from .losses import (
    full_logits_loss,
    realized_logprob,
    realized_token_advantage,
    realized_token_loss,
    sampled_token_loss,
    student_topk_loss,
    support_loss,
    teacher_topk_loss,
)
from .objective import Objective
from .weighting import importance_clip, iw_opd_weights, reduce

__all__ = [
    "Objective",
    "add_tail_bucket",
    "divergence",
    "full_logits_loss",
    "importance_clip",
    "iw_opd_weights",
    "realized_logprob",
    "realized_token_advantage",
    "realized_token_loss",
    "reduce",
    "sampled_token_loss",
    "student_topk_loss",
    "support_divergence",
    "support_loss",
    "teacher_topk_loss",
]
