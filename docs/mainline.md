# Mainline Reproduction

The default paper mainline is `coast_paper61_7`.

Key parameters:

- `frame_scorer=qframe`
- `qframe_interp=true`
- `qframe_use_gumbel=false`
- `tsg_stride=4`
- `tsg_max_samples=60`
- `tsg_mosaic_size=1`
- `tsg_mosaic_mode=center`
- `tsg_mosaic_radius=4`
- `window_select=window_topk`
- `top_k_windows=8`
- `window_radius=4`
- `window_agg_radius=4`
- `window_nms_radius=4`
- `multi_window_group=true`
- `max_windows_per_clause=3`
- `max_window_groups=64`
- `clip_frame_count=5`
- `clip_sampling=score`
- `clip_sampling_min_gap=2`
- `max_windows_to_eval=12`
- `order_penalty=0.3`
- `use_mllm_chunker=true`
- `stage2=sa2va`
- `sam2.enabled=true`

Dry-run:

```bash
uv run coast run --experiment paper/mevis_v1_main --dry-run
```

Paper key file:

`paper/mevis_v1_main` declares `keys/mevis_v1.txt`. Full paper reproduction
expects this file to exist and contain one `dataset/video/exp_id` key per line.
`coast run` fails fast when the configured key file is missing. For smoke runs
that intentionally ignore the paper key set, pass `--ignore-missing-keys` and
use `--max-samples`.

Stage1 planning run:

```bash
uv run coast run --experiment paper/mevis_v1_main --stage stage1 --run-id smoke --max-samples 1 --ignore-missing-keys
```

This stage writes one JSON file per sample under `artifacts/stage1/`. The
default scorer is `fake`, `from-json` is available for deterministic score
fixtures, and `qframe` runs real LongCLIP scoring.

Stage2 GPU smoke:

```bash
CUDA_VISIBLE_DEVICES=3 \
COAST_MODEL_ROOT=/mnt/csip-500/share/fuyijun/AI-ModelScope \
COAST_DATA_ROOT=/mnt/csip-500/share/fuyijun/momentSegSa2Va/data/video_datas \
COAST_LONGCLIP_ROOT=/mnt/csip-500/share/fuyijun/Long-CLIP \
COAST_OUTPUT_ROOT=/mnt/csip-500/share/fuyijun/COAST/runs \
uv run coast run --experiment paper/mevis_v1_main \
  --stage stage2 --scoring-mode qframe --backend sa2va \
  --max-samples 5 --run-id mevis_stage2_5samples --ignore-missing-keys
```

Set `CUDA_VISIBLE_DEVICES` explicitly on shared machines. COAST does not yet
auto-select the emptiest GPU, and background vLLM/LISA processes can consume
enough memory to make Sa2VA/SAM2 fail.

When GT is available, Stage2 writes metrics to `metrics.jsonl`, `state.json`,
and `summary.json`. Missing GT samples are counted as `missing_gt` and are not
included in aggregate `J`, `F`, or `J&F`.

Stable comparison preset:

```bash
uv run coast run --method coast_stable_uniform --dataset mevis --split valid_u --dry-run
```
