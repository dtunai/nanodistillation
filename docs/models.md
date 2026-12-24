# Models

From the model cards and configuration files as of 24 December 2026, and what follows for this library.

| | Qwen4-35B-A3B | Inkling-2-Mini | Inkling-2-Small |
|---|---|---|---|
| Repository | `Qwen/Qwen4-35B-A3B` | `thinkingmachines/Inkling-2-Mini` | `thinkingmachines/Inkling-2-Small`, `-MXFP8` |
| Licence | Apache-2.0 | Apache-2.0 | Apache-2.0 |
| Size | 35B parameters, 3B active | 26.4B, 3.4B active | 594B, 17B active |
| Class in transformers 5.27 | `Qwen4MoeForConditionalGeneration`; text only, `Qwen4MoeForCausalLM` | `Inkling2LoopForConditionalGeneration`; text only, `Inkling2LoopForCausalLM` | `Inkling2ForConditionalGeneration`; text only, `Inkling2ForCausalLM` |
| Vocabulary | 248,320 | 201,024, of which the model scores the first 200,058 | as Mini |
| End tokens | two: 248046 (`<\|im_end\|>`) and 248044 | 200006 | 200006 |
| Thinking | `reasoning_effort`: `xhigh`, `high` (default), `low`, `off` | `reasoning_effort`: `none` to `max`, or a number from 0 to 0.99 (default 0.9); the lowest does not switch reasoning off entirely | see its card |
| Tokenizer | its own code on the card, `trust_remote_code=True` | no tokenizer class of its own in transformers 5.27 | as Mini |
| Served by | vLLM and SGLang, by its card | vLLM and SGLang, by its card | vLLM, by vLLM's recipe; nothing found for SGLang |

- **As a served teacher** each works with every recipe that a served teacher supports, since only token ids and
  log-probabilities cross the wire. The student needs the teacher's tokenizer, so the student is a model of the same
  family; `check_tokenizer` is the guard. Inkling-2-Small is a teacher only: it needs hundreds of gigabytes of GPU
  memory.
- **As a student in this process** the model has to return logits over the vocabulary for `input_ids` and support
  `generate`. The text-only classes of both families do, with random weights of toy size, for `opd`, `gkd`,
  `opd_student_topk` and `sdft`. `AutoModelForCausalLM` maps Qwen 4's configuration to the text-only class and has no
  entry for Inkling 2's, whose class is named directly.
- **Thinking** is a chat-template argument: `chat_template_kwargs={"reasoning_effort": "off"}`. Qwen 4's generation
  prompt ends with an opened `<think>` when thinking is on, so student and teacher need the same setting there.
  Inkling 2's template writes the effort into a system line and opens nothing; the model writes its own turn marker.
- **End tokens** are read from the tokenizer and from the model's generation configuration, so Qwen 4 stops at
  either of its two.
