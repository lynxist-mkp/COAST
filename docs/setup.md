# Setup

COAST separates CPU-safe project dependencies from the GPU runtime stack.

```bash
uv sync --group dev
```

For GPU experiments, use the scripted uv flow:

```bash
UV_TORCH_BACKEND=auto scripts/env/sync_gpu.sh
```

This installs `torch>=2.7`, `torchvision>=0.22`, `pillow>=10`, and `vllm>=0.10`
with `uv pip --torch-backend=auto`. FlashAttention is installed separately from
a matching Dao-AILab official GitHub release wheel; COAST does not silently
compile it from source. To override uv backend selection, set
`UV_TORCH_BACKEND=cu128`, `cu129`, or `cu130`.

Set `COAST_SKIP_FLASH_ATTN=1` only for debugging. `coast doctor --strict-gpu`
will report that as an incomplete performance environment.

Required local paths:

```bash
export COAST_DATA_ROOT=/path/to/momentSegSa2Va/data
export COAST_MODEL_ROOT=/mnt/csip-500/share/fuyijun/AI-ModelScope
export COAST_OUTPUT_ROOT=/path/to/coast/runs
export COAST_LONGCLIP_ROOT=/mnt/csip-500/share/fuyijun/Long-CLIP
```

`COAST_DATA_ROOT` may point either to `momentSegSa2Va/data` or directly to
`momentSegSa2Va/data/video_datas`; COAST normalizes the latter form.

Use `configs/local.example.yaml` as the template for machine-local settings.
Do not commit `configs/local.yaml`.

Strict GPU validation:

```bash
uv run coast doctor --strict-gpu
```

The current ModelScope registry is `configs/models/modelscope.yaml`. It expects
these local assets under `COAST_MODEL_ROOT`:

- `ByteDance/Sa2VA-Qwen3-VL-4B`
- `Qwen/Qwen3-VL-4B-Instruct`
- `BeichenZhang/LongCLIP-L/longclip-L.pt`
- `facebook/sam2-hiera-large/sam2_hiera_large.pt`
- `facebook/sam_vit_h_4b8939.pth`
- `openai/clip-vit-large-patch14`
- optional LISA and Chat-UniVi model directories
