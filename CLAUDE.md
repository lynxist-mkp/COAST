# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

COAST is a RefVOS (Referring Video Object Segmentation) experiment toolkit. The stable paper mainline (`paper/mevis_v1_main`, method `coast_paper61_7`) runs: MLLM chunker → LongCLIP/QFrame scoring (GPU-batched) → WindowTop-k → score-aware clip sampling → Sa2VA clip masks → SAM2 full-video propagation (multi-process parallel) → J&F evaluation.

## Commands

```bash
# CPU-safe dev setup
uv sync --group dev

# GPU setup (installs torch, vllm, transformers via uv pip)
UV_TORCH_BACKEND=auto scripts/env/sync_gpu.sh

# Environment checks
uv run coast doctor                # paths, models, datasets, torch
uv run coast doctor --strict-gpu   # full GPU runtime validation
uv run coast doctor --mock         # CPU-safe CI check

# Run the mainline (dry-run first to validate config)
uv run coast run --experiment paper/mevis_v1_main --dry-run
uv run coast run --experiment paper/mevis_v1_main --stage stage2

# Run with GPU batch optimizations
uv run coast run --experiment paper/mevis_v1_main --stage stage2 \\
  --scoring-mode qframe --sam2-parallel-workers -1

# Run ad-hoc variations
uv run coast run --method coast_stable_uniform --dataset mevis --split valid_u --stage stage2

# Web observability UI
uv run coast web --host 127.0.0.1 --port 8123

# Export dataset keys
uv run coast export-keys --dataset mevis --split valid_u --out keys/mevis_v1.txt

# Analyze completed runs
uv run coast analyze --runs runs/paper_mevis_v1_main/*

# Run all tests (CPU-safe, no GPU required)
uv run pytest

# Run a single test
uv run pytest tests/test_stage1.py::test_rule_chunker_splits_temporal_connectors
```

## Architecture

### Two-stage pipeline

The `cmd_run` function in `src/coast/cli/__init__.py` orchestrates the pipeline:

1. **Stage1** (`src/coast/methods/stage1.py`): Scores sampled frames and selects clip windows.
   - Expression chunking (rule-based `,`/`then` splitting or MLLM via `src/coast/methods/mllm_chunker.py`)
   - Frame scoring (fake / from-json / qframe via LongCLIP in `src/coast/scoring/qframe.py`)
   - Window selection (`window_topk` or `frame_topk` in `src/coast/methods/windows.py`)
   - Clip indices selection (score-aware sampling in `src/coast/methods/__init__.py`)
   - Output: `StageOneResult` with selected clip frames and score maps

2. **Stage2** (`_run_stage2_samples` / `_run_stage2_samples_cached`): Runs segmentation and SAM2 propagation in 4 batch phases.
   - **Phase 1**: QFrame scoring via LongCLIP (`src/coast/scoring/qframe.py`) — supports cross-sample GPU batching with auto batch size via `src/coast/env/gpu_monitor.py`
   - **Phase 2**: Stage1 plan construction from cached scores (CPU-only)
   - **Phase 3**: Sa2VA clip masks (`src/coast/segmentation/sa2va.py`) — per-clip segmentation
   - **Phase 4**: SAM2 full-video propagation (`src/coast/segmentation/sam2.py`) — supports multi-process parallel execution (`--sam2-parallel-workers`)
   - Evaluates J&F metrics (`src/coast/evaluation/__init__.py`) against ground truth RLE masks
   - Output: `StageTwoResult` with clip/full mask paths and metrics

### Configuration system (`src/coast/config/__init__.py`)

Layered YAML configs in `configs/` merge experiment → method + dataset + backend + runtime. Key types are frozen dataclasses: `MethodConfig`, `DatasetConfig`, `BackendConfig`, `Sam2Config`, `RuntimeConfig`, `PathsConfig`, `ResolvedConfig`. Path templates (`${data_root}`, `${model_root}`, `${output_root}`) are expanded from environment variables.

GPU batch tuning fields in `RuntimeConfig`:
- `scoring_batch_size: int = 0` — 0=auto (based on free GPU memory), >0=manual override
- `scoring_mem_safety_factor: float = 0.8` — fraction of free GPU memory usable for batch scoring
- `sam2_parallel_workers: int = 0` — 0=sequential, -1=auto, >0=manual worker count

Existence checks for new backends/datasets: validate via `src/coast/datasets/__init__.py` (`check_dataset_assets`), `src/coast/segmentation/__init__.py` (`SUPPORTED_BACKENDS`).

### Caching (`src/coast/cache.py`)

Fingerprint-based incremental cache stored at `$COAST_OUTPUT_ROOT/cache/` (or `$COAST_CACHE_ROOT`). Five cache phases: `qframe_scores`, `stage1_plans`, `clip_masks`, `full_masks`, `metrics`. Fingerprints are SHA-256 of canonicalized JSON capturing method config, model identity (mtime+size), sample signature, and scorer identity. Use `--no-cache` to disable, `--refresh-cache` to overwrite.

### Web UI (`src/coast/web/`)

FastAPI app serving Jinja2 templates. Main pages: Runs, Run Detail, Failures, Compare, Reviews, Sample Review. The `WebRunIndexService` (`indexing.py`) scans the output root and maintains an in-memory snapshot with background refresh. Review data is stored in SQLite via `SQLiteReviewStore` (`review_store.py`). View models and filtering logic are in `viewmodels.py`.

### Tracking (`src/coast/tracking/__init__.py`)

`RunState` tracks per-sample completion, skip reasons, and metrics in `state.json`. Supports resume (default) and retry modes (`--retry-mode failed|missing`).

### Key dependencies

- **GPU path**: torch, transformers, qwen-vl-utils, vllm, flash_attn
- **GPU memory monitor**: `src/coast/env/gpu_monitor.py` — auto batch/worker sizing from free GPU memory
- **LongCLIP**: loaded dynamically from `$COAST_LONGCLIP_ROOT` via `importlib`
- **Sa2VA**: ByteDance/Sa2VA-Qwen3-VL-4B loaded via HuggingFace transformers
- **SAM2**: vendored in `src/third_parts/sam2/` (Meta SAM2 with COAST modifications)
- **Evaluation**: pycocotools for RLE decoding, numba-accelerated boundary/IoU in `src/coast/evaluation/_accelerated.py`

### Running the test suite

Tests are CPU-safe and require no GPU. They use the `FakeScorer` and mock data. Test utilities like `make_sample()` are defined inline (no shared conftest.py).

### Environment variables

| Variable | Purpose |
|---|---|
| `COAST_DATA_ROOT` | Dataset root (auto-normalizes `video_datas` subpath) |
| `COAST_MODEL_ROOT` | Model registry root |
| `COAST_OUTPUT_ROOT` | Run output directory |
| `COAST_LONGCLIP_ROOT` | Long-CLIP repo checkout (default: `/mnt/csip-500/share/fuyijun/Long-CLIP`) |
| `COAST_CACHE_ROOT` | Override cache directory |
| `UV_TORCH_BACKEND` | Set to `auto` for GPU env scripts |
| `COAST_DOCTOR_FORCE_MISSING` | Comma-separated packages to report as missing in doctor |

### Output structure per run

```
runs/<experiment>/<run_id>/
  config.resolved.yaml    # fully resolved config
  selected_keys.txt       # sample keys in execution order
  state.json              # per-sample progress & skips
  metrics.jsonl           # one JSON line per evaluated sample
  summary.json            # aggregate metrics and cache stats
  samples.csv             # sample metadata table
  logs/run.log            # structured event log (JSON lines)
  artifacts/
    stage1/<key>.json     # StageOneResult per sample
    stage2/<key>/
      result.json         # StageTwoResult
      clip_masks.npy      # Sa2VA clip predictions
      full_masks.npy      # SAM2 full-video predictions (if enabled)
```
