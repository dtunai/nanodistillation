# Next to other libraries

## Miles

[Miles](https://miles.radixark.com/docs/advanced/on-policy-distillation) adds on-policy distillation to a
reinforcement-learning trainer on SGLang and Megatron. Its documentation and the module
`miles/rollout/on_policy_distillation.py` were read on 24 December 2026.

| | Miles | Here |
|---|---|---|
| What distillation is | a per-token reverse KL subtracted from the advantage of the RL estimator, `A_t - coef * KL_t` (coefficient 1.0 by default) | the whole loss; no reward term beside it |
| The estimate of the KL | on the sampled token, or on 16 tokens: the student's top-k, the teacher's, their intersection, union or symmetric difference, weighted by the student's probabilities, the teacher's, or equally | on the sampled token, the teacher's top-k, the student's top-k, or the whole vocabulary |
| Does the divergence have its own gradient | by its documentation no: it is a number in the advantage | yes for the top-k and whole-vocabulary modes; forward KL and the mixture as well as reverse KL |
| Teachers | behind SGLang, or loaded in the Megatron trainer; several, routed per sample, with a reserved `default` | in this process, behind vLLM or behind SGLang; several, routed per row, with a `default`; the student itself (starting weights, current weights, moving average) shown more than the student |
| Scale | a distributed trainer on Megatron with rollouts from SGLang | one process |

Taken from Miles: the default teacher. Taken from the paper Miles cites for its top-k estimate (arXiv 2604.13016):
the recipe `opd_student_topk`, which is that paper's equation 5 as a loss. Not taken: the top-k estimate as a reward.
A number that depends only on the tokens before position t, attached to the token sampled at t, gives no gradient in
expectation at t; it needs returns over later tokens to act, and this library has no estimator of returns.

## What this adds to TRL, and what it does not

TRL 1.20 already ships trainers for most of these methods. This library does not replace them. It adds:

- **one step for all methods**, so that a new method is a recipe of a few lines and not a new trainer;
- **SGLang**, which TRL does not use (no mention of it in TRL 1.20's source);
- **a served teacher projected onto the student's own top-k tokens**, through SGLang's `token_ids_logprob_rows`.
  TRL's served paths work on the teacher's top-k or on the realized token;
- **a recipe for OPSD**, for which TRL has no trainer;
- **a fake server** that answers in vLLM's and SGLang's formats, so that the whole loop runs on a laptop.

It does not have what TRL's trainers have: distributed training, weight synchronisation with a vLLM server, vLLM in the
trainer's process, adapter-aware teachers, tool-calling environments, asynchronous rollout workers, vision models.
A student that is sampled from a server must have its current weights there; this library only offers
`SGLangServer.update_weights_from_disk` and `load_lora_adapter`, and leaves the timing to the caller.
