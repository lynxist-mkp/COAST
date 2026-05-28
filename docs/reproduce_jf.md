# COAST J&F Reproduction Guide

## Quick Start

Run all 5 datasets:
```bash
./scripts/reproduce_jf.sh
```

Dry-run first to validate:
```bash
./scripts/reproduce_jf.sh --dry-run
```

## Individual Dataset Commands

### 1. MeViS V1 (793 samples, valid_u split)

```bash
uv run coast run --experiment paper/mevis_v1_main --stage stage2 \
  --scoring-mode qframe --sam2-parallel-workers -1
```

### 2. MeViS V2 (869 samples, valid_u split)

```bash
uv run coast run --experiment paper/mevis_v2_main --stage stage2 \
  --scoring-mode qframe --sam2-parallel-workers -1
```

### 3. Ref-DAVIS17 (valid split)

```bash
uv run coast run --experiment paper/davis17_main --stage stage2 \
  --scoring-mode qframe --sam2-parallel-workers -1
```

### 4. Ref-YTVOS (valid split)

```bash
uv run coast run --experiment paper/ytvos_main --stage stage2 \
  --scoring-mode qframe --sam2-parallel-workers -1
```

### 5. Long-RVOS (valid split)

```bash
uv run coast run --experiment paper/longrvos_main --stage stage2 \
  --scoring-mode qframe --sam2-parallel-workers -1
```

## Options

| Flag | Description |
|------|-------------|
| `--dry-run` | Validate config without running |
| `--max-samples N` | Limit to first N samples (smoke test) |
| `--sam2-parallel-workers -1` | Auto-detect GPU workers (default) |
| `--scoring-mode qframe` | Use LongCLIP scoring (COAST default) |
| `--retry-mode missing` | Resume incomplete run |

## Dataloader Location

COAST does **not** use PyTorch DataLoader. The dataset loading is in:

```
src/coast/datasets/__init__.py
```

Key function: `collect_samples()` returns `list[SampleEntry]`

Dataset configs are in:
```
configs/dataset/
  ├── mevis.yaml
  ├── davis17.yaml
  ├── youtubevos.yaml
  ├── revos.yaml
  └── long_rvos.yaml
```

## Output Structure

Results are stored in:
```
runs/<experiment>/<run_id>/
  ├── config.resolved.yaml
  ├── selected_keys.txt
  ├── state.json
  ├── metrics.jsonl
  ├── summary.json          # ← Contains J&F metrics
  ├── samples.csv
  ├── logs/run.log
  └── artifacts/
      ├── stage1/<key>.json
      └── stage2/<key>/
          ├── result.json
          ├── clip_masks.npy
          └── full_masks.npy
```

## View Results

Start web UI:
```bash
uv run coast web --host 127.0.0.1 --port 8123
```

Analyze a run:
```bash
uv run python scripts/reports/verify_run.py runs/<experiment>/<run_id>
uv run python scripts/reports/analyze_failures.py runs/<experiment>/<run_id>
```
