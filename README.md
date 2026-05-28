# COAST

COAST is a reproducible and extensible RefVOS (Referring Video Object Segmentation)
experiment toolkit. It supports the full paper pipeline with a typed configuration
system, GPU-batched scoring, and multi-process parallel segmentation.

The paper mainline pipeline:

```text
MLLM chunker + LongCLIP/QFrame + WindowTop-k + score-aware clip sampling + Sa2VA + SAM2
```

> 中文文档: [README.zh-CN.md](README.zh-CN.md)

## Setup

### CPU-safe dev environment

```bash
uv sync --group dev
uv run coast doctor --mock
```

### GPU environment

```bash
UV_TORCH_BACKEND=auto scripts/env/sync_gpu.sh
uv run coast doctor --strict-gpu
```

The GPU script installs a compatible version window (`torch>=2.7,<2.9`, `torchvision>=0.22,<0.24`, `vllm>=0.10,<0.11`) aligned with the official FlashAttention wheel matrix.

### Environment Variables

COAST does not commit absolute paths. Set these before running:

```bash
export COAST_DATA_ROOT=/path/to/data
export COAST_MODEL_ROOT=/path/to/models
export COAST_OUTPUT_ROOT=/path/to/output
export COAST_LONGCLIP_ROOT=/path/to/Long-CLIP
```

## Quick Start

```bash
# Dry-run to validate config
uv run coast run --experiment paper/mevis_v1_main --dry-run

# Run with GPU optimization
uv run coast run --experiment paper/mevis_v1_main --stage stage2 \
  --scoring-mode qframe --sam2-parallel-workers -1

# Smoke test (limited samples)
uv run coast run --experiment paper/mevis_v1_main --stage stage2 --max-samples 5

# Run all tests (CPU-safe)
uv run pytest
```

## Architecture

COAST uses a two-stage pipeline:

1. **Stage1**: Expression chunking → frame scoring (LongCLIP/CLIP/SigLIP/BLIP2) → window selection → clip sampling
2. **Stage2**: QFrame scoring (GPU-batched) → Sa2VA clip masks → SAM2 full-video propagation → J&F evaluation

### Scoring Backends

| Backend | Model |
|---------|-------|
| `qframe` | LongCLIP ViT-L/14 (GPU-batched, cross-sample) |
| `clip` | OpenAI CLIP ViT-L/14 |
| `siglip` | Google SigLIP SO400M |
| `blip2` | Salesforce BLIP2 OPT-2.7B |

### Configuration

Layered YAML configs in `configs/` merge in order: experiment → method + dataset + backend + models → runtime. Path templates (`${data_root}`, `${model_root}`, `${output_root}`) are expanded from environment variables.

### Output Structure

```text
runs/<experiment>/<run_id>/
  config.resolved.yaml
  state.json
  metrics.jsonl
  summary.json
  artifacts/
    stage1/<key>.json
    stage2/<key>/
```

## Web UI

A read-only run observability UI with review metadata support:

```bash
uv run coast web --host 127.0.0.1 --port 8123
```

Pages: Runs, Run Detail, Failures, Compare, Reviews, Sample Review. Supports CSV export from multiple views.

## Documentation

- [docs/setup.md](docs/setup.md) — complete environment setup guide
- [docs/mainline.md](docs/mainline.md) — paper mainline runbook
- [docs/adding_backend.md](docs/adding_backend.md) — how to add new segmentation backends
- [docs/adding_dataset.md](docs/adding_dataset.md) — how to add new datasets
- [docs/progress.md](docs/progress.md) — development progress and roadmap

## Citation

If you use COAST in your research, please cite the corresponding paper. See [CITATION.cff](CITATION.cff).

## License

[MIT](LICENSE)

The vendored SAM2 code in `src/third_parts/sam2/` is from
[facebookresearch/sam2](https://github.com/facebookresearch/sam2) (Apache 2.0).
See its [LICENSE](src/third_parts/sam2/LICENSE) for details.
