# Backends

| | `LocalModel` | `VLLMServer` | `SGLangServer` | `TinkerModel` |
|---|---|---|---|---|
| Sample, with the log-probability of each sampled token | yes | yes | yes | yes |
| Log-probability of the realized token under the teacher | yes | yes | yes | yes |
| The teacher's own top-k | yes | yes | yes | yes |
| Tokens the caller names, at every position | yes | no | yes | yes |
| Full logits | yes | no | no | no |
| An objective at a temperature other than 1 | yes | no | no | no |
| Its tokenizer compared with the student's (`check_tokenizer`) | not needed | yes, `/tokenize` | yes, `/tokenize` | yes |

So `sampled_token` and `teacher_topk` objectives work everywhere, `full_logits` needs a teacher in this process, and
`student_topk` needs a local, an SGLang or a Tinker teacher. The step raises `NotImplementedError` with that
explanation when a recipe asks a backend for what it cannot return.

- **vLLM** is asked the way TRL 1.20's own client asks it: prompt plus completion as token ids to `/v1/completions`
  with `prompt_logprobs=k` and `max_tokens=1`. Start the server with `--max-logprobs k` for k above 20.
- **SGLang** is asked through its native `/generate`: `input_ids`, `max_new_tokens=0`, `return_logprob`,
  `logprob_start_len`, `top_logprobs_num`, and `token_ids_logprob_rows` for tokens the caller names.
- **Tinker** is asked through a sampling client: `compute_logprobs` for the realized token, and `sample` with
  `include_prompt_logprobs`, `topk_prompt_logprobs` and `target_prompt_logprobs` for the rest. See [tinker.md](tinker.md).
- **`nanodistillation.testing.FakeServer`** answers vLLM's and SGLang's shapes from a model in this process, and
  **`nanodistillation.testing.fake_tinker`** stands in for the Tinker SDK. They are for tests and laptops.

## Temperature

A teacher's log-probabilities have to be at the objective's temperature. A teacher in this process gives them at any
temperature. vLLM, SGLang and Tinker score a given sequence at temperature 1 whatever the request says, because
prompt positions pass through no sampling step, so with them the objective has to be at temperature 1. Any other is
refused, not answered at temperature 1.

## The log-probabilities of sampled tokens

A sampler reports a log-probability for every token it draws, and backends differ in which one. `Rollouts.logprobs_are_raw`
says which: the model's own, before temperature, top-k and top-p, or the one after the temperature.

| Sampler | Reports | To change it |
|---|---|---|
| `LocalModel` | the model's own | `sample_logprobs="processed"` |
| `VLLMServer` | the model's own (the server's default, `--logprobs-mode raw_logprobs`) | start the server with `--logprobs-mode processed_logprobs` and pass `logprobs_mode="processed_logprobs"` |
| `SGLangServer` | after the temperature (the server's default) | start the server with `SGLANG_RETURN_ORIGINAL_LOGPROB=1` and pass `original_logprobs=True` |
| `TinkerModel` | not said to be the model's own | pass `raw_sample_logprobs=True` |

A distillation loss compares the student's own log-probability with the teacher's, so the step uses the recorded
ones only when they are the model's own, or when the samples were drawn at temperature 1 without top-k or top-p,
where the two are the same number. Otherwise it takes the student's from its own forward pass. TRL's trainers want
the other kind: `rollout_func` warns when a sampler reports the model's own for samples drawn at another temperature.

## Optional weight sync for served student rollouts

By default the student samples in this process (`LocalModel`). To offload rollout generation to a dedicated SGLang or
vLLM server and keep its weights on-policy, pass `sampler=` together with `sync_sampler_steps=1` (or a custom
`WeightSync`):

```python
from nanodistillation import NanoDistillationTrainer, WeightSync
from nanodistillation.backends import SGLangServer

sampler = SGLangServer("http://localhost:30001", admin_api_key="...")
trainer = NanoDistillationTrainer(
    student,
    training_args,
    dataset,
    tokenizer,
    "opd_topk",
    teacher=SGLangServer("http://localhost:30000"),
    sampler=sampler,
    sync_sampler_steps=1,
)
```

- **`mode="disk"`** (default for full-weight `SGLangServer`): saves to `/dev/shm` (or `staging_dir`) and calls
  `/update_weights_from_disk` (server needs `SGLANG_ADMIN_API_KEY`).
- **`mode="lora"`** (default for PEFT/LoRA models on SGLang or vLLM): saves only the adapter and hot-swaps via
  `/load_lora_adapter` (SGLang) or `/v1/load_lora_adapter` + `/reset_prefix_cache` (vLLM with
  `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`).
- **`mode="nccl"`** (default for full-weight `VLLMServer`): streams tensors GPU-to-GPU via vLLM's NCCL weight-transfer
  engine (optional `trl` + `vllm`, server started with `--weight-transfer-config '{"backend": "nccl"}'`).

In hand-written loops, call `nd.sync_weights(student, sampler)` or `syncer.step(student, step)`. Under DDP, FSDP and
DeepSpeed, sharded parameters are gathered across ranks, only owning ranks issue server updates, and a distributed
barrier holds sampling until reload finishes.
