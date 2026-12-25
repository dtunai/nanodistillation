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
| Scale | a distributed trainer on Megatron with rollouts from SGLang | single-GPU or multi-GPU (DDP, FSDP, DeepSpeed, `device_map="auto"`) with optional served rollouts and weight sync |

Taken from Miles: the default teacher. Taken from the paper Miles cites for its top-k estimate (arXiv 2604.13016):
the recipe `opd_student_topk`, which is that paper's equation 5 as a loss. Not taken: the top-k estimate as a reward.
A number that depends only on the tokens before position t, attached to the token sampled at t, gives no gradient in
expectation at t; it needs returns over later tokens to act, and this library has no estimator of returns.

## NVIDIA NeMo RL

[NVIDIA NeMo RL](https://docs.nvidia.com/nemo/rl/about) is a Ray-orchestrated post-training and RL framework built on
Megatron-LM / PyTorch DTensor for training, vLLM and SGLang for rollouts, NIXL/RDMA weight transfer, and NeMo Gym for
multi-turn environments. It includes on-policy distillation (`DistillationLossFn`, async GRPO with `adv_estimator: opd`).

| | NeMo RL | Here |
|---|---|---|
| Stack | Ray cluster + Megatron-LM / DTensor + vLLM / SGLang + NeMo Gym | `torch` + `transformers` (+ optional `trl`, `cuda-core`), no Ray or Megatron |
| Scale | multi-node Slurm/Ray clusters (tens to hundreds of GPUs) | 1–8+ GPUs (DDP, FSDP, DeepSpeed, `device_map="auto"`, or Tinker) |
| Methods | token-level distillation and MOPD via `adv_estimator: opd` | 11 recipes (`opd`, `gkd`, `opd_topk`, `opd_student_topk`, `iw_opd`, `mopd`, `sdft`, `opsd`, `sdpo`, …) through one step |
| Fast rollouts + weight sync | Ray workers + NIXL/RDMA `CheckpointEngine` | optional `WeightSync` / `sync_sampler_steps` (SGLang disk/LoRA, vLLM LoRA or NCCL) |

Use NeMo RL when you already run multi-node Megatron/Ray clusters or need NeMo Gym interactive environments; use this
library when you want a light PyTorch/Transformers framework covering the whole family of distillation and
self-distillation recipes without cluster boilerplate.

## What this adds to TRL, and what it does not

TRL 1.20 already ships trainers for most of these methods. This library does not replace them. It adds:

- **one step for all methods**, so that a new method is a recipe of a few lines and not a new trainer;
- **SGLang**, which TRL does not use (no mention of it in TRL 1.20's source);
- **a served teacher projected onto the student's own top-k tokens**, through SGLang's `token_ids_logprob_rows`.
  TRL's served paths work on the teacher's top-k or on the realized token;
- **a recipe for OPSD**, for which TRL has no trainer;
- **optional lightweight weight sync (`WeightSync`)** for both SGLang (disk / LoRA) and vLLM (LoRA / NCCL).

It does not have everything TRL's trainers have: vLLM in the trainer's process, adapter-aware teachers without a copy,
tool-calling environments, asynchronous rollout workers, or vision models.
