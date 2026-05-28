# Environment Setup

COAST separates CPU-safe project dependencies from the GPU runtime stack.

## CPU Development

```bash
uv sync --group dev
uv run coast doctor --mock
```

## GPU Setup

```bash
UV_TORCH_BACKEND=auto scripts/env/sync_gpu.sh
```

This installs a version window compatible with the official FlashAttention wheel matrix:
`torch>=2.7,<2.9`, `torchvision>=0.22,<0.24`, `vllm>=0.10,<0.11`.
Set `UV_TORCH_BACKEND=cu128`, `cu129`, or `cu130` to override the auto-detected CUDA backend.

Set `COAST_SKIP_FLASH_ATTN=1` only for debugging. `coast doctor --strict-gpu` treats
a missing FlashAttention install as an incomplete performance environment.

## Required Environment Variables

```bash
export COAST_DATA_ROOT=/path/to/data
export COAST_MODEL_ROOT=/path/to/models
export COAST_OUTPUT_ROOT=/path/to/output
export COAST_LONGCLIP_ROOT=/path/to/Long-CLIP
```

`COAST_DATA_ROOT` may point to either the parent data directory or directly to the
`video_datas` subdirectory; COAST normalizes it automatically.

## Strict GPU Validation

```bash
uv run coast doctor --strict-gpu
```

Checks: `nvidia-smi`, CUDA torch, torchvision, vllm, flash_attn, ftfy, pillow,
setuptools, transformers, qwen_vl_utils, hydra, omegaconf.

## Model Registry

`configs/models/modelscope.yaml` expects these local resources under `COAST_MODEL_ROOT`:

- `ByteDance/Sa2VA-Qwen3-VL-4B`
- `Qwen/Qwen3-VL-4B-Instruct`
- `BeichenZhang/LongCLIP-L/longclip-L.pt`
- `facebook/sam2-hiera-large/sam2_hiera_large.pt`
- `facebook/sam_vit_h_4b8939.pth`
- `openai/clip-vit-large-patch14`
- Optional LISA and Chat-UniVi model directories

## Local Config Template

Copy `configs/local.example.yaml` to `configs/local.yaml` and edit. Do not commit
`configs/local.yaml` (it is in `.gitignore`).

## External Backends

`lisa` and `referdino` backends require external git repositories. See
[docs/adding_backend.md](../adding_backend.md) for setup details. Verify with:

```bash
uv run coast doctor --backend <name>
```

## Web UI

```bash
uv run coast web --host 127.0.0.1 --port 8123
```

Pages: Runs, Run Detail, Failures, Compare, Reviews, Sample Review.
Review data is stored in SQLite under `${XDG_CACHE_HOME:-~/.cache}/coast/web/app-data/`.
