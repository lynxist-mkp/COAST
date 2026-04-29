# 主干复现

默认论文主干是 `coast_paper61_7`。

关键参数：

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

dry-run：

```bash
uv run coast run --experiment paper/mevis_v1_main --dry-run
```

论文 key 文件：

`paper/mevis_v1_main` 声明了 `keys/mevis_v1.txt`。这个文件是从 paper-suite 子集复制出来的冻结版 MeViS V1 论文 key 集，包含 793 个 `dataset/video/exp_id` key。配套的 `keys/mevis_v2.txt` 包含 869 个可用于 GT 的 MeViS V2 子集。本地 `video_datas/mevis/valid_u` 元数据总共包含 907 个表达。

在正式运行前先验证 key 文件：

```bash
uv run coast validate-keys --dataset mevis --split valid_u --keys keys/mevis_v1.txt
```

当前 MeViS V1 key 文件的预期验证摘要是 `total=793`、`metric_ready=793`、`missing_gt=0` 和 `unknown=0`。
对于 V2 可用于 GT 的 key 文件，预期摘要是 `total=869`、`metric_ready=869`、`missing_gt=0` 和 `unknown=0`。
当配置的 key 文件缺失时，`coast run` 会快速失败。临时 fixture 或临时冒烟运行可以传入 `--ignore-missing-keys` 来绕过已配置的 key 文件，但论文运行不应使用它。

Stage1 规划运行：

```bash
uv run coast run --experiment paper/mevis_v1_main --stage stage1 --run-id smoke --max-samples 1 --ignore-missing-keys
```

该阶段会在 `artifacts/stage1/` 下为每个样本写入一个 JSON 文件。默认打分器是 `fake`，`from-json` 可用于确定性的分数 fixture，而 `qframe` 会运行真实的 LongCLIP 打分。

Stage2 GPU 冒烟测试：

```bash
CUDA_VISIBLE_DEVICES=3 \
COAST_MODEL_ROOT=/mnt/csip-500/share/fuyijun/AI-ModelScope \
COAST_DATA_ROOT=/mnt/csip-500/share/fuyijun/momentSegSa2Va/data/video_datas \
COAST_LONGCLIP_ROOT=/mnt/csip-500/share/fuyijun/Long-CLIP \
COAST_OUTPUT_ROOT=/mnt/csip-500/share/fuyijun/COAST/runs \
uv run coast run --experiment paper/mevis_v1_main \
  --stage stage2 --scoring-mode qframe --backend sa2va \
  --max-samples 5 --run-id mevis_v1_stage2_5samples
```

Stage2 已经是当前主干的一部分，并默认使用全局批缓存。中断后重新运行同一命令，COAST 会复用已完成的 QFrame 分数、Stage1 规划、Sa2VA clip masks、SAM2 full masks 和 metrics，然后只补齐缺失部分。新的 `--run-id` 也可以复用同一个全局缓存，同时写入新的 run 本地产物。

通常只需要两个缓存开关：

```bash
# 强制重算本次运行触及的缓存条目。
uv run coast run --experiment paper/mevis_v1_main \
  --stage stage2 --scoring-mode qframe --backend sa2va \
  --max-samples 5 --run-id mevis_v1_stage2_5samples_refresh \
  --refresh-cache

# 为调试禁用全局缓存。
uv run coast run --experiment paper/mevis_v1_main \
  --stage stage2 --scoring-mode qframe --backend sa2va \
  --max-samples 5 --run-id mevis_v1_stage2_5samples_no_cache \
  --no-cache
```

在共享机器上请显式设置 `CUDA_VISIBLE_DEVICES`。COAST 目前还不会自动选择最空的 GPU，而后台的 vLLM/LISA 进程可能会消耗足够多的内存，导致 Sa2VA/SAM2 失败。

当有 GT 可用时，Stage2 会将 metrics 写入 `metrics.jsonl`、`state.json` 和 `summary.json`。缺少 GT 的样本会被计为 `missing_gt`，并且不会计入聚合的 `J`、`F` 或 `J&F`。`summary.json` 还会报告缓存命中/未命中计数，这样你就能看出恢复运行是否复用了昂贵的输出。

在 5 样本运行稳定之后，再用 `--max-samples 20` 重复一次，然后再启动完整的 793-key 主干运行。

稳定对比预设：

```bash
uv run coast run --method coast_stable_uniform --dataset mevis --split valid_u --dry-run
```
