# Setup

COAST separates core Python dependencies from GPU-specific packages.

```bash
uv sync --group dev
uv sync --extra torch-cu128
uv sync --extra flash-attn
```

`flash-attn` is optional. COAST should keep `mllm_attn_impl=auto` semantics in
model code and fall back to PyTorch SDPA when FlashAttention is unavailable.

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

The current ModelScope registry is `configs/models/modelscope.yaml`. It expects
these local assets under `COAST_MODEL_ROOT`:

- `ByteDance/Sa2VA-Qwen3-VL-4B`
- `Qwen/Qwen3-VL-4B-Instruct`
- `BeichenZhang/LongCLIP-L/longclip-L.pt`
- `facebook/sam2-hiera-large/sam2_hiera_large.pt`
- `facebook/sam_vit_h_4b8939.pth`
- `openai/clip-vit-large-patch14`
- optional LISA and Chat-UniVi model directories
