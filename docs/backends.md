# Backends

| | `LocalModel` | `VLLMServer` | `SGLangServer` |
|---|---|---|---|
| Sample, with the log-probability of each sampled token | yes | yes | yes |
| Log-probability of the realized token under the teacher | yes | yes | yes |
| The teacher's own top-k | yes | yes | yes |
| Tokens the caller names, at every position | yes | no | yes |
| Full logits | yes | no | no |
| Its tokenizer compared with the student's (`check_tokenizer`) | not needed | yes, `/tokenize` | yes, `/tokenize` |

So `sampled_token` and `teacher_topk` objectives work everywhere, `full_logits` needs a teacher in this process, and
`student_topk` needs a local or an SGLang teacher. The step raises `NotImplementedError` with that explanation when a
recipe asks a backend for what it cannot return.

- **vLLM** is asked the way TRL 1.20's own client asks it: prompt plus completion as token ids to `/v1/completions`
  with `prompt_logprobs=k` and `max_tokens=1`.
- **SGLang** is asked through its native `/generate`: `input_ids`, `max_new_tokens=0`, `return_logprob`,
  `logprob_start_len`, `top_logprobs_num`, and `token_ids_logprob_rows` for tokens the caller names.
- **`nanodistillation.testing.FakeServer`** answers both shapes from a model in this process. It is for tests and laptops.
