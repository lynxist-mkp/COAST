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

Stage1 planning run:

```bash
uv run coast run --experiment paper/mevis_v1_main --stage stage1 --run-id smoke
```

This stage writes one JSON file per sample under `artifacts/stage1/`. The
default scorer is `fake`, and `from-json` is available for deterministic score
fixtures. Real LongCLIP/QFrame loading is intentionally deferred to the next
migration stage.

Stable comparison preset:

```bash
uv run coast run --method coast_stable_uniform --dataset mevis --split valid_u --dry-run
```
