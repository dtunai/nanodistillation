# Tinker

**Status:** experimental.

[Tinker](https://tinker-docs.thinkingmachines.ai/) is the training API of Thinking Machines Lab. The weights and the
forward pass stay on the service; the client samples, builds the data and names the loss. Two classes speak it:

- `nanodistillation.backends.TinkerModel` wraps a Tinker sampling client as a sampler and a scorer. A model on Tinker
  can then teach a student that runs anywhere, in every recipe that does not need full logits.
- `nanodistillation.integrations.tinker.TinkerStudent` trains a student that lives on Tinker, with a teacher that
  runs anywhere.

```
pip install "nanodistillation[tinker]"
```

## A teacher on Tinker

```python
import tinker
from nanodistillation.backends import TinkerModel

service = tinker.ServiceClient()  # reads TINKER_API_KEY
teacher = TinkerModel(service.create_sampling_client(base_model="thinkingmachines/Inkling-2-Small").result())
```

It is a scorer like `VLLMServer` and `SGLangServer`: pass it as `teacher=` to `distill_step`, to
`NanoDistillationTrainer` or to a `Router`. It returns the log-probability of the realized token, its own top-k, and
the log-probabilities of tokens the caller names (Tinker's `target_prompt_logprobs`), so objectives on the student's
own top tokens work with it. It scores at temperature 1.

## A student on Tinker

```python
import nanodistillation as nd
from nanodistillation.integrations.tinker import TinkerStudent

training = service.create_lora_training_client(base_model="thinkingmachines/Inkling-2-Mini-Base", rank=32).result()
student = TinkerStudent(training)
tokenizer = training.get_tokenizer()

for rows in batches:  # rows: [{"prompt": ...}, ...]
    metrics = student.distill_step(
        tokenizer, rows, nd.get("opd"), teacher=teacher, max_completion_length=256, learning_rate=1e-4
    )
```

One call samples from the student's current weights, has the teacher score the samples, sends the gradients, takes
the optimizer step and makes a new sampler. Without `learning_rate` the gradients add up, and the optimizer step and
`student.refresh()` are yours. The teacher can be a `TinkerModel`, a `VLLMServer`, an `SGLangServer`, a `LocalModel`
or a dict of them for a routed recipe. The other arguments are those of `distill_step`.

## Which training call carries a recipe

| Recipe | Training call | Needs |
|---|---|---|
| `opd`, `iw_opd`, `mopd` | `forward_backward(..., "importance_sampling")`, the teacher's log-ratio as the advantage | samples whose recorded log-probabilities are the student's own |
| `opd_topk` | `forward_backward_custom` | |
| `opd_student_topk`, `sdft`, `sdpo_paper` | `forward_backward_custom` | `TinkerStudent(..., sample_top_k=k)` with k at least the recipe's `top_k`; a teacher that scores named tokens or runs in this process |
| `sdpo` | `forward_backward_custom` | a `reward_fn` |
| `gkd`, `opsd`, `sdft_paper` | none | full logits, which Tinker does not return |

The built-in call is what Tinker's own cookbook uses for on-policy distillation and costs one pass. The custom call
has the service return the student's log-probabilities of the realized token and of the objective's tokens, and
computes this library's loss on them; Tinker's documentation gives it about 1.5 times the compute. `loss="builtin"`
or `loss="custom"` chooses; the default takes the built-in call wherever it is the same loss. With samples drawn at
another temperature, or with top-k or top-p, the recorded log-probabilities are not the student's own, and the
sampled-token recipes go through the custom call.

Either way the loss and its gradient are those of `distill_step` for a student in this process: the test suite
trains one model both ways, for every recipe in the table, and compares the gradients.

## A self-teaching recipe

Name the teacher: a `TinkerModel` on the base model for the student's starting weights, `student.sampler` for its
current ones. A moving average of the weights cannot be kept on Tinker.

```python
base = TinkerModel(service.create_sampling_client(base_model="thinkingmachines/Inkling-2-Mini-Base").result())
student = TinkerStudent(training, sample_top_k=100)
student.distill_step(tokenizer, rows, nd.get("sdft"), teacher=base, learning_rate=1e-4)
```

## Notes

- An objective at a temperature other than 1 needs logits and is refused.
- `raw_sample_logprobs=True` says that the service reports the model's own log-probabilities for sampled tokens. Left
  at False, they are used only for plain sampling at temperature 1, where the two are the same number.
- The SDK takes another address in `tinker.ServiceClient(base_url=...)` or `TINKER_BASE_URL`. Miles' multi-LoRA
  training service speaks the Tinker API; which calls it accepts is for its own documentation to say.
- `nanodistillation.testing.fake_tinker` stands in for the SDK, from a model in this process: pass it as `sdk=`. The
  test suite runs on it. It follows the names and shapes of the SDK's documentation for tinker 0.43.0.
