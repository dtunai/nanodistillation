# Testing

```
python -m pytest -q                                  # the whole suite: needs no GPU, no model download and no server
NANODISTILLATION_KERNELS=off python -m pytest -q     # the same, with PyTorch in place of the kernels
python -m pytest -m cuda                             # the CUDA kernels, on an NVIDIA GPU with cuda-core installed
```

The models in the tests are tiny and random, a fake server answers in vLLM's and SGLang's formats, and
`nanodistillation.testing.fake_tinker` stands in for the Tinker SDK. The suite holds the library to these:

- the objectives return the same numbers as TRL 1.20's own helpers for full-vocabulary, top-k and realized-token
  losses, at forward KL, reverse KL and the mixture;
- the gradient of the realized-token loss equals the gradient of the exact reverse KL in expectation;
- a teacher gives the same log-probabilities, and a method the same loss, whether it runs in this process, behind the
  vLLM-shaped server or behind the SGLang-shaped one;
- every recipe runs a step, gives the student a gradient and leaves the teacher's weights alone;
- the trainer trains for a few steps with a self-teacher and with a served teacher, and a moving-average teacher moves;
- the TRL trainers and config fields named by `trl_equivalent` exist in the installed TRL, and TRL's own `GRPOTrainer`
  trains a step with its samples drawn through `rollout_func`;
- SDPO shows each sample the demonstration TRL's trainer would show it, on random rewards and group sizes;
- with the teacher at the student's own weights the realized-token loss gives no update, at any sampling temperature
  and any objective temperature;
- a teacher log-probability missing at a sampled token is an error, not a loss; so are a teacher that answers for
  fewer positions than the completion has and a position at which it reports no tokens;
- an objective's temperature reaches a teacher in this process once, for every kind of objective, and a served
  teacher refuses a temperature it cannot apply;
- each sampler says which log-probabilities it reports, and tempered ones stay out of the loss;
- a teacher on Tinker gives the log-probabilities a local teacher gives, for the realized token, its top-k and
  named tokens; and a student trained on Tinker gets the loss and the gradient of `distill_step`, for every recipe
  that does not need full logits, through the built-in call and through the custom one;
- chat-template arguments reach the student's prompt and the teacher's separately, sampling stops at every end token,
  a served teacher with another tokenizer is refused, a router sends unknown rows to its default teacher, and
  `opd_student_topk` equals equation 5 of arXiv 2604.13016 computed by hand.

And the kernels to these:

- **Against the PyTorch code.** Loss and gradient of both kernels equal the reference computed in float64, within
  `tol * (1 + |value|)` with a `tol` of 5e-6 for the float32 build and 1e-12 for the float64 build: at alpha 0, 0.1,
  0.5, 0.9 and 1, with and without the cap, at temperature 1 and 0.7, for vocabularies of 1 to 50,000, for row counts
  that do not divide the thread count, with masked rows, with tokens of zero probability and with very large logits.
- **Gradients.** `torch.autograd.gradcheck` passes on the float64 build; each row's gradient sums to zero over the
  vocabulary; adding a constant to a row's logits changes nothing; the divergence is zero when student equals teacher
  and positive otherwise; a masked row gets a gradient of exactly zero.
- **Every objective and a whole step** give the same loss and the same gradient with the kernels and without.
- **Building.** Two threads that use the kernels for the first time at once get one library; without a compiler, or
  with one that fails, PyTorch runs with one warning; a cache folder that others can write to is not used.
- **The CUDA build** shares its arithmetic with the C build: both include `nd_kernels.h`. What is CUDA-only is the
  scaffolding: a block per row, a thread's share of the row, shared memory and the barriers between phases. The suite
  runs that scaffolding on the CPU. `tests/kernels/cuda_on_cpu.cpp` compiles `nd_cuda.cu` itself with a block of T
  threads, runs the threads of each phase forward, in reverse, shuffled, and as real threads under ThreadSanitizer,
  and requires the same bits every time and agreement with the C kernel. The source given to NVRTC also has to pass
  clang's CUDA mode. `pytest -m cuda` runs the kernels themselves against the same reference.
