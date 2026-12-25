# Layout

```
src/nanodistillation/
  __init__.py       the public names: get, available, register, distill_step, Method, Objective, ...
  step.py           distill_step: sample, score, compare; prepare and ask_teacher, its two halves
  sync.py           WeightSync and sync_weights: optional SGLang/vLLM weight sync for served rollouts
  distributed.py    DDP, FSDP, DeepSpeed, torch.compile and device_map helpers
  signals.py        TeacherSignal: what a teacher says about a batch, dense or sparse
  methods/          the recipes, grouped by who the teacher is
    registry.py       Method, register, get, available
    external.py       another model: opd, gkd, opd_topk, opd_student_topk, iw_opd
    routed.py         one of several: mopd
    self_distillation.py  the student itself: sdft, sdft_paper, opsd, sdpo, sdpo_paper
  objectives/       how student and teacher are compared at each token
    divergences.py    forward KL, reverse KL, the mixture; a few tokens with a tail
    losses.py         whole vocabulary, student's top-k, teacher's top-k, realized token
    weighting.py      position weights, the importance ratio, the reduction
    objective.py      Objective, which picks among them
  teachers/         who teaches and what they are shown
    views.py          SameContext, PrivilegedContext, Reprompt
    self_teacher.py   SelfTeacher: starting weights, current weights, moving average
    router.py         Router: one teacher per row
  backends/         where a model runs
    protocols.py      Sampler, Scorer, Rollouts
    local.py          LocalModel, in this process
    vllm.py           VLLMServer
    sglang.py         SGLangServer
    tinker.py         TinkerModel, a Tinker sampling client
    http.py           the JSON transport of the served backends
    tokenizers.py     check_tokenizer
  kernels/          the loss over the vocabulary in C and CUDA
    nd_kernels.h      the numerics, written once
    nd_cpu.c, nd_cuda.cu   the two builds
    _c.py, _cuda.py   building, loading and launching
  training/         NanoDistillationTrainer, a transformers.Trainer
  integrations/     trl.py: rollout_func and trl_equivalent; tinker.py: TinkerStudent
  testing/          FakeServer: vLLM's and SGLang's formats from a model in this process; fake_tinker: the Tinker SDK's
tests/              one folder per package above; tests/kernels/ also holds the CPU stand-in for a CUDA block
examples/           GPU examples: opd_served_teacher.py, distill_local_gpu.py, self_distill_gpu.py, bench_kernels.py
```
