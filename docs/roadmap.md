# Roadmap

The parts of a complete framework for this family of methods, and where this version stands:

| Part | Here |
|---|---|
| Rollout source: live, stale, cached or mixed samples | Partly. Live samples from this process or a served SGLang/vLLM sampler (with optional `WeightSync` every N steps); samples drawn elsewhere can be passed in. No mixing with a static dataset. |
| Context builder: a student view and a teacher view | Yes: `SameContext`, `PrivilegedContext`, `Reprompt`. |
| Scorer protocol with local, vLLM, SGLang and Tinker backends | Yes. No hidden states or routed experts in the record. |
| Router and aggregator | Partly. One teacher per row, with a default. No per-token weights, no domain normalisation, no random-subset scoring. |
| Teacher state: frozen, live, moving average | Yes. No interpolation with the initial teacher, no scheduled refresh. |
| Divergences and estimators | Yes: forward, reverse and the mixture; whole vocabulary, top-k with a tail, realized token; three clips. No baselines. |
| Advantage composer | Partly. Teacher log-ratio with clip and position weights. No mix with a verifier's reward or an RL advantage, which is what Miles does. |
| Token masks and weights | Partly. Leading tokens can be skipped. No spans, no per-domain budgets. |
| Tokenizer guard | Partly. A local teacher with another vocabulary size is refused. A served teacher's `/tokenize` is compared with the student's tokenizer on a few texts and the special tokens. |
| Diagnostics | Partly. Mean student and teacher log-probability, length, the share of tokens the teacher did not report. |
| Where the student trains | Single GPU or multi-GPU in this process (DDP, FSDP v1/v2, DeepSpeed, `device_map="auto"`, separate `teacher_device`), or on Tinker (experimental) for every recipe that does not need full logits. |
