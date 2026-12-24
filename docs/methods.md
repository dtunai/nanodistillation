# Methods

```python
import nanodistillation as nd
nd.available()   # ['gkd', 'iw_opd', 'mopd', 'opd', 'opd_student_topk', 'opd_topk', 'opsd', 'sdft', 'sdft_paper', 'sdpo', 'sdpo_paper']
```

| Recipe | Teacher | Shown to the teacher | Objective | Source | Same method in TRL 1.20 |
|---|---|---|---|---|---|
| `opd` | another model | the same prompt | reverse KL on the realized token | Thinking Machines Lab, "On-Policy Distillation", 2025 | nearest: `ServerDistillationTrainer` |
| `gkd` | another model, in this process | the same prompt | generalized JSD over the vocabulary | arXiv 2306.13649 | `DistillationTrainer` |
| `opd_topk` | another model, usually served | the same prompt | divergence on the teacher's top-k, with a tail bucket | a served teacher returns only its top-k | `AsyncDistillationTrainer` |
| `opd_student_topk` | another model, in this process or behind SGLang | the same prompt | reverse KL on the student's top 16, both sides renormalized on them | arXiv 2604.13016, equation 5 | none |
| `iw_opd` | another model | the same prompt | realized-token reverse KL, weighted by position | arXiv 2606.22600 | `IWOPDTrainer` |
| `mopd` | one of several, by `teacher_id`, with an optional `default` | the same prompt | reverse KL on the realized token, advantage clipped at 5 | arXiv 2606.30406 (its third stage) | `DistillationTrainer` with a dict of teachers |
| `sdft` | the student at its starting weights | prompt plus `privileged_context` | mixture divergence on the student's top 100, importance-clipped | TRL's settings for arXiv 2601.19897 | `SDFTTrainer`, its defaults |
| `sdft_paper` | a moving average of the student | prompt plus `privileged_context` | forward KL over the vocabulary | arXiv 2601.19897 as its authors ran it | `SDFTTrainer` with other settings |
| `opsd` | the student at its starting weights | prompt plus `privileged_context` | forward KL over the vocabulary, each term capped | arXiv 2601.18734 | none |
| `sdpo` | a moving average of the student | a successful attempt, and feedback | reverse KL on the realized token, importance-clipped | TRL's settings for arXiv 2601.20802 | `SDPOTrainer`, its defaults |
| `sdpo_paper` | a moving average of the student | a successful attempt, and feedback | Jensen-Shannon on the student's top 100, with a tail | arXiv 2601.20802 as it describes its loss | `SDPOTrainer` with other settings |

The two `_paper` recipes exist because the papers and TRL's defaults differ. The SDFT paper uses a moving-average
teacher and, by its repository's note, forward KL for every reported result; TRL defaults to the starting weights and a
mixture on the top 100. The SDPO paper adopts a Jensen-Shannon form; TRL defaults to the realized token.

`nanodistillation.integrations.trl.trl_equivalent(nd.get("sdft"))` returns the TRL trainer, its config class and the settings that match a
recipe, or None for `opsd` and `opd_student_topk`. The defaults of `sdft`, `sdpo`, `iw_opd`, `opd_topk` and `opd` are TRL's defaults, and a
test checks that against the installed TRL.

## What each recipe covers

| Recipe | Implements | Not included |
|---|---|---|
| `opd` | The post's loss and estimator; several samples per prompt | Keeping a served sampler's weights current, which is left to the caller |
| `gkd` | The divergence, at every beta | The paper's mixing of student samples with a fixed dataset (its lambda) |
| `opd_topk` | TRL's served-teacher loss on the teacher's top-k | |
| `opd_student_topk` | Equation 5 of arXiv 2604.13016: reverse KL on the student's top-k, both sides renormalized | Miles' use of the same support as a number in the advantage |
| `iw_opd` | The position weights as TRL implements them | |
| `mopd` | Routing by domain, the log-ratio advantage, the clip at 5, the token mean | The top-64 form with its correction term; training the specialists; the second round |
| `sdft`, `sdpo` | TRL's defaults | The papers' own settings, which are `sdft_paper` and `sdpo_paper` |
| `sdft_paper` | Moving-average teacher, forward KL over the vocabulary, skipped leading tokens | The paper's prompt template |
| `opsd` | Frozen starting weights, forward KL, the cap on each term | The paper's prompt template |
| `sdpo_paper` | Jensen-Shannon on the student's top 100 with a tail, a successful sibling as demonstration, a moving-average teacher | Feedback written by the environment for each attempt (it is a dataset column, as in TRL); the mix with a policy-gradient loss; interpolation with the first teacher |
