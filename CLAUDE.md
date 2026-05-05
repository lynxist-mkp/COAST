# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

COAST is a RefVOS (Referring Video Object Segmentation) experiment toolkit. The paper mainlines are `paper/mevis_v1_main` (MeViS V1, J&F=61.7) and `paper/mevis_v2_main` (MeViS V2, J&F=59.4), both using method `coast_paper61_7`. Pipeline: MLLM chunker → LongCLIP/QFrame scoring (GPU-batched) → WindowTop-k → score-aware clip sampling → Sa2VA clip masks → SAM2 full-video propagation (multi-process parallel) → J&F evaluation. See `configs/experiments/paper.yaml` for the full experiment registry.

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

# Limit sample count for smoke tests
uv run coast run --experiment paper/mevis_v1_main --stage stage2 --max-samples 5

# Retry only failed/missing samples (requires existing run-id and state.json)
uv run coast run --experiment paper/mevis_v1_main --stage stage2 --retry-mode missing

# Run ad-hoc variations
uv run coast run --method coast_stable_uniform --dataset mevis --split valid_u --stage stage2

# Run parameter sweeps (dry-run to preview, --execute to run)
uv run coast sweep --sweep configs/sweeps/window_sampling.yaml --dry-run
uv run coast sweep --sweep configs/sweeps/component_ablation.yaml --execute --stop-on-error

# Validate keys against dataset
uv run coast validate-keys --dataset mevis --split valid_u --keys keys/mevis_v1.txt

# Web observability UI
uv run coast web --host 127.0.0.1 --port 8123

# Export dataset keys
uv run coast export-keys --dataset mevis --split valid_u --out keys/mevis_v1.txt

# Analyze completed runs
uv run coast analyze --runs runs/paper_mevis_v1_main/*

# Run verification and failure analysis on a completed run
uv run python scripts/reports/verify_run.py runs/<experiment>/<run_id>
uv run python scripts/reports/analyze_failures.py runs/<experiment>/<run_id>

# Run all tests (CPU-safe, no GPU required)
uv run pytest

# Run a single test
uv run pytest tests/test_stage1.py::test_rule_chunker_splits_temporal_connectors
```

Key CLI flags:
- `--scoring-mode`: `fake` | `from-json` | `qframe` (LongCLIP) | `clip` (OpenAI CLIP ViT-L/14) | `siglip` (SigLIP SO400M) | `blip2` (BLIP2 OPT-2.7B)
- `--max-samples N`: limit to first N samples (for smoke testing)
- `--retry-mode missing|failed`: resume an incomplete run (stage2 only)
- `--ignore-missing-keys`: skip keys not found in dataset (smoke testing only)
- `--no-cache` / `--refresh-cache`: cache control
- `--sam2-parallel-workers N`: SAM2 multi-process parallelism (0=sequential, -1=auto)
- `--sa2va-parallel-workers N`: Sa2VA multi-process parallelism (0=sequential, -1=auto)
- `--mllm-chunker-batch-size N`: MLLM chunker batch size (0=auto, 1=sequential)

### Paper experiment registry

The `experiments` subcommand manages the paper experiment catalog defined in `configs/experiments/paper.yaml`:

```bash
# List all experiments (filterable by --group, --repo, --status)
uv run coast experiments list
uv run coast experiments list --group sota
uv run coast experiments list --group component_ablation

# Show the resolved CLI command for an experiment
uv run coast experiments show mevis_v1_main

# Check execution status (reads summary.json from output dirs)
uv run coast experiments status
uv run coast experiments status --group scorer_swap

# Run a single experiment, a group, or all runnable experiments
uv run coast experiments run mevis_v1_main --dry-run
uv run coast experiments run --group component_ablation --dry-run
uv run coast experiments run --all --dry-run

# Export results as LaTeX table or plain-text summary
uv run coast experiments export --group sota --format latex
uv run coast experiments export --group sota --format summary --out status.txt
```

The `--all` flag runs every `repo: coast` + `status: runnable` experiment. Use `--repo us-tsg` to also include pending-migration experiments. `--stop-on-error` aborts the batch on first failure.

Available groups: `sota`, `scorer_swap`, `window_ablation`, `budget_scan`, `window_radius_scan`, `component_ablation`, `backend_swap`.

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
   - **Phase 3**: Sa2VA clip masks (`src/coast/segmentation/sa2va.py`) — per-clip segmentation, supports multi-process parallel execution (`--sa2va-parallel-workers`)
   - **Phase 4**: SAM2 full-video propagation (`src/coast/segmentation/sam2.py`) — supports multi-process parallel execution (`--sam2-parallel-workers`)
   - Evaluates J&F metrics (`src/coast/evaluation/__init__.py`) against ground truth RLE masks
   - Output: `StageTwoResult` with clip/full mask paths and metrics

### Scoring backends (`src/coast/scoring/`)

Scoring backends implement the `FrameScorer` protocol defined in `scoring/__init__.py`. They are selected via `--scoring-mode` and instantiated by `_build_scorer()` in `src/coast/cli/__init__.py`. Each provides a scoring cost for every frame given an expression clause.

| Backend | File | Model | Method |
|---|---|---|---|
| `qframe` | `qframe.py` | LongCLIP ViT-L/14 | Image-text cosine similarity (GPU-batched, cross-sample batching) |
| `clip` | `clip.py` | OpenAI CLIP ViT-L/14 | Image-text cosine similarity (single-sample batching) |
| `siglip` | `siglip.py` | Google SigLIP SO400M | Image-text similarity via `SiglipModel` (single-sample batching) |
| `blip2` | `blip2.py` | Salesforce BLIP2 OPT-2.7B | Image-text matching via conditional generation loss (per-frame iteration) |

New scorers in `clip.py`, `siglip.py`, and `blip2.py` are currently imported inline by `_build_scorer()` and not yet registered in `scoring/__init__.py` exports. Model paths are resolved through `modelscope.yaml` entries (`clip_vit_large_patch14`, `siglip_so400m`, `blip2_opt_2_7b`).

### Configuration system (`src/coast/config/__init__.py`)

Layered YAML configs in `configs/` merge in order: `experiment/` → `method/` + `dataset/` + `backend/` + `models/` → `runtime` (inline). Key types are frozen dataclasses: `MethodConfig`, `DatasetConfig`, `BackendConfig`, `Sam2Config`, `RuntimeConfig`, `PathsConfig`, `ResolvedConfig`. Path templates (`${data_root}`, `${model_root}`, `${output_root}`) are expanded from environment variables.

Config directory layout:
```
configs/
  experiment/paper/   # 实验 YAML 文件（mevis_v1_main.yaml 等），通过 --experiment 引用
  experiments/        # paper.yaml — 权威实验注册表，供 `coast experiments` 使用
  method/             # coast_paper61_7.yaml, coast_stable_uniform.yaml, coast_test_no_chunker.yaml
  dataset/            # mevis.yaml, revos.yaml, davis17.yaml, youtubevos.yaml, long_rvos.yaml
  backend/            # sa2va.yaml, sam3lite.yaml, lisa.yaml, mllm_sam2.yaml, referdino.yaml
  models/             # modelscope.yaml (模型注册表)
  sweeps/             # window_sampling.yaml, budget_scan.yaml, component_ablation.yaml, scorer_swap_mevis.yaml
```

注意：`configs/experiments/` 仅包含 `paper.yaml`（注册表）；实际的实验 YAML 文件位于 `configs/experiment/paper/`。

GPU batch tuning fields in `RuntimeConfig`:
- `scoring_batch_size: int = 0` — 0=auto (based on free GPU memory), >0=manual override
- `scoring_mem_safety_factor: float = 0.8` — fraction of free GPU memory usable for batch scoring
- `sam2_parallel_workers: int = 0` — 0=sequential, -1=auto, >0=manual worker count
- `sa2va_parallel_workers: int = 0` — 0=sequential, -1=auto, >0=manual worker count
- `mllm_chunker_batch_size: int = 0` — 0=auto, 1=sequential, >1=manual batch size

Existence checks for new backends/datasets: validate via `src/coast/datasets/__init__.py` (`check_dataset_assets`), `src/coast/segmentation/__init__.py` (`SUPPORTED_BACKENDS`).

### Caching (`src/coast/cache.py`)

Fingerprint-based incremental cache stored at `$COAST_OUTPUT_ROOT/cache/` (or `$COAST_CACHE_ROOT`). Five cache phases in strict order: `qframe_scores` → `stage1_plans` → `clip_masks` → `full_masks` → `metrics`. Fingerprints are SHA-256 of canonicalized JSON via `qframe_fingerprint()`, `stage1_fingerprint()`, and `mask_fingerprint()` — capturing method config, model identity (mtime+size), sample signature, and scorer identity. Any config or model change automatically invalidates downstream caches. Use `--no-cache` to disable, `--refresh-cache` to overwrite.

### Experiment registry (`src/coast/experiments/__init__.py`)

`ExperimentManifest` loads the authoritative experiment catalog from `configs/experiments/paper.yaml`. Each `ExperimentSpec` maps to a `coast run` command via `resolve_command()`. `experiments run` shells out via `subprocess.run(["uv", "run", "coast", "run", ...])` — each experiment runs in an isolated subprocess. `check_status()` reads `summary.json` from output directories to determine run completion. The `experiments` CLI subcommand (`cmd_experiments`) wraps listing, running (single/group/all), status checks, and LaTeX/plain-text export.

### Sweeps (`src/coast/cli/__init__.py` → `cmd_sweep`)

Sweep configs in `configs/sweeps/` define parameter grids over method/dataset/backend/experiment combinations. `--execute` runs the sweep jobs sequentially (with `--stop-on-error` support); without it, `--dry-run` prints planned jobs.

### Web UI (`src/coast/web/`)

FastAPI app serving Jinja2 templates. Main pages: Runs, Run Detail, Failures, Compare, Reviews, Sample Review. The `WebRunIndexService` (`indexing.py`) scans the output root and maintains an in-memory snapshot with background refresh. Review data is stored in SQLite via `SQLiteReviewStore` (`review_store.py`). View models and filtering logic are in `viewmodels.py`.

### Tracking (`src/coast/tracking/__init__.py`)

`RunState` is a JSON-backed per-run state machine (`state.json`). It tracks `selected` keys, `completed` samples with their `metrics` (J/F/J&F), and `skips` with reason strings. On resume with the same `run_id` and key list, already-completed samples are skipped. `--retry-mode missing` re-runs only samples absent from `state.json`; `--retry-mode failed` also re-runs samples with `stage1_failed`/`stage2_failed` skip reasons. Metrics are also written incrementally to `metrics.jsonl` (append-only JSON lines). `GPUTiming` (`scoring_s`, `sa2va_s`, `sam2_s`, `total_s()`, `total_hours()`) is stored in `RunState.gpu_timing` and serialized to both `state.json` and `summary.json` (as `scoring_gpu_s`, `sa2va_gpu_s`, `sam2_gpu_s`, `total_gpu_s`, `total_gpu_hours`).

### Reports (`src/coast/reports/`)

`run_validation.py` validates cross-file consistency between `summary.json`, `state.json`, `metrics.jsonl`, and `logs/run.log`. `failures.py` classifies failed samples by stage, failure type, and error message. Equivalent standalone scripts exist at `scripts/reports/verify_run.py` and `scripts/reports/analyze_failures.py`.

### Key documentation

- [`docs/mainline.md`](docs/mainline.md) — step-by-step mainline runbook (dry-run → smoke → 20-sample → full run)
- [`docs/setup.md`](docs/setup.md) — environment setup and web UI details
- [`docs/progress.md`](docs/progress.md) — current development progress
- [`docs/coast_inheritance_roadmap.md`](docs/coast_inheritance_roadmap.md) — inherited capabilities and refactoring roadmap
- [`docs/09_STD_Baseline_Config.md`](docs/09_STD_Baseline_Config.md) — standard baseline config reference (V1 J&F=61.70, V2 J&F=59.37)
- [`docs/stage2_repair_benchmark.md`](docs/stage2_repair_benchmark.md) — retry-mode repair benchmark on real runs
- [`docs/web/web_prd.md`](docs/web/web_prd.md) — web UI product requirements
- [`docs/adding_backend.md`](docs/adding_backend.md) / [`docs/adding_dataset.md`](docs/adding_dataset.md) — guides for adding new backends/datasets

### Key dependencies

- **GPU path**: torch, transformers, qwen-vl-utils, vllm, flash_attn
- **GPU memory monitor**: `src/coast/env/gpu_monitor.py` — auto batch/worker sizing from free GPU memory
- **LongCLIP**: loaded dynamically from `$COAST_LONGCLIP_ROOT` via `importlib`
- **Sa2VA**: ByteDance/Sa2VA-Qwen3-VL-4B loaded via HuggingFace transformers
- **SAM2**: vendored in `src/third_parts/sam2/` (Meta SAM2 with COAST modifications)
- **Evaluation**: pycocotools for RLE decoding, numba-accelerated boundary/IoU in `src/coast/evaluation/_accelerated.py`

### Package structure

Python 3.11–3.12. Entry point chain: `src/coast/cli/__main__.py` → `coast.cli:main()` (defined in `pyproject.toml`). Two top-level packages under `src/`:
- `src/coast/` — core application: CLI, config, datasets, experiments, methods, scoring, segmentation, evaluation, tracking, web, env, reports
- `src/third_parts/sam2/` — vendored Meta SAM2 with COAST modifications (video predictor, image predictor, model backbones)

### Segmentation backends (`src/coast/segmentation/`)

Segmentation backends implement the `Segmenter` protocol defined in `segmentation/__init__.py`. `SUPPORTED_BACKENDS` maps backend names to their segmenter classes and Sa2VA model IDs. To add a new backend, register it in `SUPPORTED_BACKENDS` and follow [`docs/adding_backend.md`](docs/adding_backend.md). The two active backends:
- **Sa2VA** (`sa2va.py`): ByteDance/Sa2VA-Qwen3-VL-4B loaded via HuggingFace transformers, produces per-clip binary masks
- **SAM2** (`sam2.py`): Meta SAM2 for full-video propagation from clip masks, vendored in `src/third_parts/sam2/`

### Utility scripts (`scripts/`)

| Script | Purpose |
|---|---|
| `scripts/env/sync_gpu.sh` | GPU 环境安装（torch, vllm, transformers） |
| `scripts/env/install_flash_attn_prebuilt.py` | 预编译 FlashAttention wheel 安装器 |
| `scripts/reports/verify_run.py` | 运行目录跨文件一致性校验 |
| `scripts/reports/analyze_failures.py` | 按阶段和错误类型分类失败样本 |
| `scripts/launch/` | 常用实验的一次性启动脚本 |
| `scripts/run_tools/bench_scorers.py` | 对所有评分器进行基准测试，报告每个评分器的 GPU 小时数 |
| `scripts/run_tools/compute_gt_coverage.py` | 从 stage1 结果与 GT 掩码计算 GT 覆盖率 |

### Running the test suite

Tests are CPU-safe and require no GPU. 18 test files in `tests/`, roughly one per module. They use `FakeScorer` and mock data. Test utilities like `make_sample()` are defined inline (no shared `conftest.py`). The `coast` CLI entry point is tested in `test_cli.py`.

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
  summary.json            # aggregate metrics, cache stats, and GPU timing (scoring_gpu_s, sa2va_gpu_s, sam2_gpu_s, total_gpu_hours)
  samples.csv             # sample metadata table
  logs/run.log            # structured event log (JSON lines)
  artifacts/
    stage1/<key>.json     # StageOneResult per sample
    stage2/<key>/
      result.json         # StageTwoResult
      clip_masks.npy      # Sa2VA clip predictions
      full_masks.npy      # SAM2 full-video predictions (if enabled)
```
