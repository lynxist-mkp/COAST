# Paper Mainline Runbook

This document describes the COAST paper mainline execution flow for both human
engineers and AI agents. It covers only the committed and verified mainline;
experimental features are out of scope.

## Mainline Definition

The recommended paper mainline is `paper/mevis_v1_main`.

```text
MLLM chunker -> QFrame/LongCLIP -> WindowTop-k + score-aware clip sampling
-> Sa2VA clip segmentation -> SAM2 full-video propagation -> MeViS evaluation
```

## Workflow

### 1. Dry-Run (Config Validation)

```bash
uv run coast run --experiment paper/mevis_v1_main --dry-run
```

Checks that all configs merge correctly without errors.

### 2. Smoke Test (5-20 Samples)

```bash
uv run coast run --experiment paper/mevis_v1_main --stage stage2 --max-samples 5
```

Expand to 20 samples (`--max-samples 20`) once the 5-sample run completes cleanly.

### 3. Full Run

```bash
uv run coast run --experiment paper/mevis_v1_main --stage stage2 \
  --scoring-mode qframe --sam2-parallel-workers -1
```

This runs Stage2 for all samples with GPU-batched QFrame scoring and multi-process
SAM2 propagation.

### 4. Result Verification

```bash
uv run python scripts/reports/verify_run.py runs/<experiment>/<run_id>
uv run python scripts/reports/analyze_failures.py runs/<experiment>/<run_id>
```

### 5. Retry Failed/Missing Samples

```bash
uv run coast run --experiment paper/mevis_v1_main --stage stage2 --retry-mode missing
```

Uses an existing `run_id` and `state.json` to skip completed samples and re-run only
failures or missing entries.

## Key Parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| `--experiment` | `paper/mevis_v1_main` | Paper mainline |
| `--stage` | `stage2` | Full pipeline including SAM2 propagation |
| `--scoring-mode` | `qframe` | LongCLIP/QFrame GPU-batched scoring |
| `--sam2-parallel-workers` | `-1` | Auto-select based on GPU memory |
| `--sa2va-parallel-workers` | `-1` | Auto-select based on GPU memory |

## Output Structure

```text
runs/<experiment>/<run_id>/
  config.resolved.yaml
  state.json          # per-sample progress
  metrics.jsonl       # per-sample J/F/J&F
  summary.json        # aggregate metrics
  artifacts/
    stage1/<key>.json        # StageOneResult
    stage2/<key>/result.json # StageTwoResult
```

## Troubleshooting

- GPU OOM during scoring: reduce `--scoring-batch-size` manually
- Config validation errors: check `config.resolved.yaml` in the output directory
- SAM2 propagation slow: increase `--sam2-parallel-workers`
- MLLM chunker batch: set `--mllm-chunker-batch-size` (default: auto)

For the complete Chinese guide, see [docs/mainline.md](../mainline.md).
