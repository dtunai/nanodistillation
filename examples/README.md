# GPU Examples

All examples run directly on NVIDIA GPUs with real Hugging Face models, real datasets (`openai/gsm8k`), `bfloat16`
training, and single- or multi-GPU execution.

Install the library with TRL/datasets/accelerate (and optionally CUDA kernels):

```bash
pip install -e ".[trl]"
# Optional: fused CUDA vocabulary loss kernels (match your PyTorch CUDA major version)
pip install -e ".[cuda12]"  # or ".[cuda13]"
```

| Script | Method(s) | Teacher | Hardware |
|---|---|---|---|
| [opd_served_teacher.py](opd_served_teacher.py) | `opd`, `opd_topk`, `opd_student_topk`, `iw_opd` | SGLang or vLLM GPU server | 1 GPU or multi-GPU DDP / FSDP (`torchrun`) |
| [distill_local_gpu.py](distill_local_gpu.py) | `gkd`, `opd`, `opd_topk`, `opd_student_topk`, `iw_opd` | Local GPU model | 1 GPU, 2 GPUs (auto split), `device_map="auto"`, or multi-GPU DDP |
| [self_distill_gpu.py](self_distill_gpu.py) | `sdft`, `sdft_paper`, `opsd`, `sdpo`, `sdpo_paper` | Student itself (`base` / `ema`) | 1 GPU, 2 GPUs (`--teacher-device cuda:1`), or multi-GPU DDP / FSDP |
| [bench_kernels.py](bench_kernels.py) | `dense_divergence` kernel benchmark | — | 1 NVIDIA GPU (`cuda-core` installed) |

## Quick commands

### 1. Served teacher (SGLang or vLLM) + multi-GPU student

Start a teacher server on GPUs 4–7 (or another node):

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 python -m sglang.launch_server \
  --model-path Qwen/Qwen3-8B --port 30000 --tp 4
# Or with vLLM:
# CUDA_VISIBLE_DEVICES=4,5,6,7 vllm serve Qwen/Qwen3-8B --port 8001 --tensor-parallel-size 4 --max-logprobs 64
```

Distill the student on GPUs 0–3 with DDP:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 examples/opd_served_teacher.py \
  --student Qwen/Qwen3-1.7B \
  --backend sglang \
  --teacher-url http://localhost:30000 \
  --method opd_topk
```

Optional: offload student rollout generation to a dedicated SGLang/vLLM server with automatic weight sync every step:

```bash
SGLANG_ADMIN_API_KEY=sync-secret CUDA_VISIBLE_DEVICES=2 python -m sglang.launch_server \
  --model-path Qwen/Qwen3-1.7B --port 30001

CUDA_VISIBLE_DEVICES=0 python examples/opd_served_teacher.py \
  --student Qwen/Qwen3-1.7B \
  --backend sglang --teacher-url http://localhost:30000 \
  --sampler-url http://localhost:30001 --sampler-backend sglang \
  --sampler-admin-api-key sync-secret --sync-sampler-steps 1
```

### 2. Local GPU teacher (`gkd` full-vocabulary distillation with CUDA kernels)

Automatically places the student on `cuda:0` and the teacher on `cuda:1` when 2+ GPUs are visible:

```bash
python examples/distill_local_gpu.py \
  --student Qwen/Qwen3-1.7B \
  --teacher Qwen/Qwen3-4B \
  --method gkd
```

Or run data-parallel across 4 GPUs:

```bash
torchrun --nproc_per_node=4 examples/distill_local_gpu.py \
  --student Qwen/Qwen3-1.7B \
  --teacher Qwen/Qwen3-4B \
  --method gkd
```

### 3. Self-distillation (`sdft`, `opsd`, `sdpo`)

1 GPU:

```bash
python examples/self_distill_gpu.py --model Qwen/Qwen3-1.7B --method sdft
```

2 GPUs (student on `cuda:0`, frozen/EMA self-teacher on `cuda:1`):

```bash
python examples/self_distill_gpu.py --model Qwen/Qwen3-1.7B --method sdft_paper --teacher-device cuda:1
```

Multi-GPU DDP with `sdpo` and exact-answer math verification:

```bash
torchrun --nproc_per_node=4 examples/self_distill_gpu.py \
  --model Qwen/Qwen3-1.7B \
  --method sdpo \
  --num-generations 4
```

### 4. CUDA kernel benchmark

```bash
python examples/bench_kernels.py
```
