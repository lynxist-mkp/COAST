# COAST

COAST is a clean RefVOS experiment repository extracted from US-TSG. It keeps
the reproducible core, typed experiment configuration, unified dataset samples,
and stable run outputs while leaving historical scripts and local paths behind.

Default mainline: `coast_paper61_7`, the paper MeViS V1 61.70 protocol:

```text
LongCLIP/QFrame + WindowTop-k + score-aware sampling(g=2)
+ mllmChunker + Sa2VA + SAM2
```

## Setup

Core install is CPU-safe and keeps GPU packages out of the base environment:

```bash
uv sync --group dev
```

GPU experiments should use the scripted uv flow. It lets uv select the PyTorch
CUDA backend from the installed driver and installs vLLM from its official
prebuilt path.

```bash
UV_TORCH_BACKEND=auto scripts/env/sync_gpu.sh
```

`scripts/env/sync_gpu.sh` installs an official-wheel-compatible GPU window:
`torch>=2.7,<2.9`, `torchvision>=0.22,<0.24`, `ftfy>=6.3`, `pillow>=10`,
`setuptools<81`, and `vllm>=0.10,<0.11` with `uv pip --torch-backend=auto`.
The upper bounds are not GPU-architecture locks; they keep the environment
inside Dao-AILab's official FlashAttention v2.8.3 wheel matrix. `ftfy` and
`setuptools<81` satisfy Long-CLIP tokenizer/runtime imports. If no prebuilt
wheel exists for the active torch/CUDA/Python/ABI combination, the script fails
instead of compiling from source silently.

The script defaults `UV_CACHE_DIR` to `.uv-cache/` under the repo so large GPU
wheels do not fill the home filesystem.

COAST does not commit local absolute paths. Set paths through env vars:

```bash
export COAST_DATA_ROOT=/path/to/momentSegSa2Va/data
export COAST_MODEL_ROOT=/mnt/csip-500/share/fuyijun/AI-ModelScope
export COAST_OUTPUT_ROOT=/path/to/coast/runs
export COAST_LONGCLIP_ROOT=/mnt/csip-500/share/fuyijun/Long-CLIP
```

`COAST_DATA_ROOT` can also point directly at `.../data/video_datas`; COAST will
normalize it to the parent data directory internally.

Then check the machine:

```bash
uv run coast doctor
uv run coast doctor --strict-gpu
```

CPU-safe CI check:

```bash
uv run coast doctor --mock
```

## Main Commands

```bash
uv run coast run --experiment paper/mevis_v1_main --dry-run
uv run coast run --method coast_paper61_7 --dataset mevis --split valid_u --dry-run
uv run coast sweep --sweep configs/sweeps/window_sampling.yaml --dry-run
uv run coast export-keys --dataset mevis --split valid_u --out keys/mevis_v1.txt
uv run coast analyze --runs runs/paper_final/*
```

Non-dry execution currently runs Stage1 planning: it loads samples, splits
expressions, scores frames, proposes windows, selects prompt frames, and writes
reproducible Stage1 artifacts. `fake` and `from-json` remain lightweight scorer
modes; `qframe` loads LongCLIP lazily from `COAST_LONGCLIP_ROOT` and the
ModelScope `longclip_l` checkpoint. Sa2VA, SAM2, and external backends still
remain Stage2 follow-up work.

```bash
uv run coast run --experiment paper/mevis_v1_main --stage stage1 --run-id smoke
uv run coast run --experiment paper/mevis_v1_main --stage stage1 --scoring-mode from-json --scores-file scores.json
uv run coast run --experiment paper/mevis_v1_main --stage stage1 --scoring-mode qframe --run-id qframe_smoke
```

## Output Layout

```text
runs/<experiment>/<run_id>/
  config.resolved.yaml
  selected_keys.txt
  state.json
  metrics.jsonl
  summary.json
  samples.csv
  logs/run.log
  artifacts/
```
