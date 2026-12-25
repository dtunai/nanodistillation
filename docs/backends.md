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
