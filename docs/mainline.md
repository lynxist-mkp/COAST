# 主干复现

本文档是 COAST 当前论文主线的运行手册。
它面向两类读者：

- 人类工程师：需要知道“怎么跑、怎么看结果、哪里出问题”。
- Agent：需要一个可以直接遵循的、决策足够完整的运行与验收流程。

本文档只描述当前**已提交且已验证**的主线，不覆盖未提交的实验性实现。

## 主干定义

结论：当前推荐的论文主线是 `paper/mevis_v1_main`，不是任意 Stage2 组合。

默认实验：

```text
paper/mevis_v1_main
```

默认主链路：

```text
MLLM chunker -> QFrame/LongCLIP -> WindowTop-k + score-aware clip sampling -> Sa2VA clip segmentation -> SAM2 full-video propagation -> MeViS evaluation
```

关键 method/backend 参数及含义：

- `frame_scorer=qframe`
  - 使用真实 LongCLIP/QFrame 打分，而不是 `fake` 或 `from-json`。
- `qframe_interp=true`
  - 启用 QFrame 插值逻辑，符合当前论文主线配置。
- `use_mllm_chunker=true`
  - 使用 Qwen3-VL-4B-Instruct 做多子句结构化拆句，而不是只依赖规则拆句。
- `tsg_stride=4`
  - Stage1 时间采样步长。
- `tsg_max_samples=60`
  - Stage1 每个表达默认最大采样候选数。
- `window_select=window_topk`
  - 使用窗口 top-k 选择策略，而不是简单均匀采样。
- `top_k_windows=8`
  - Stage1 保留的窗口数。
- `multi_window_group=true`
  - 对多子句表达启用窗口组搜索，而不是只比较单个候选窗。
- `max_windows_per_clause=3`
  - 每个子句最多保留 3 个候选窗参与窗口组搜索。
- `max_window_groups=64`
  - 限制窗口组搜索的组合数，避免表达复杂时组合爆炸。
- `clip_frame_count=5`
  - Stage2 的 clip 级处理帧数。
- `clip_sampling=score`
  - 根据 Stage1/QFrame 分数选 clip，而不是纯时间均匀抽样。
- `clip_sampling_min_gap=2`
  - 论文主线使用 `score-aware sampling + min_gap=2`，与 `61.7` 的 MeViS V1 结果对应。
- `max_windows_to_eval=12`
  - Stage1 输出到 Stage2 的最大候选窗口数。
- `stage2=sa2va`
  - 当前推荐的 Stage2 backend。
- `sam2.enabled=true`
  - 开启 SAM2 全视频传播。

这组参数的目标是稳定复现当前 COAST 主线，而不是最大化探索空间。

当前控制/稳定对照配置是 `coast_stable_uniform`。它保留相同的 MLLM chunker、`window_topk` 和多窗口组逻辑，只把 `clip_sampling` 切到 `uniform`，用于和论文主线做可比对照。

## 运行前提

结论：在运行主线前，先把环境变量和缓存位置固定好，否则很多问题会在运行中期才暴露。

建议环境变量：

```bash
export COAST_DATA_ROOT=/mnt/csip-500/share/fuyijun/momentSegSa2Va/data
export COAST_MODEL_ROOT=/mnt/csip-500/share/fuyijun/AI-ModelScope
export COAST_OUTPUT_ROOT=/mnt/csip-500/share/fuyijun/coast-runs
export COAST_LONGCLIP_ROOT=/mnt/csip-500/share/fuyijun/Long-CLIP
export UV_CACHE_DIR=/mnt/csip-500/share/fuyijun/.uv-cache
```

说明：

- `COAST_DATA_ROOT` 可以指向 `.../data`，也可以直接指向 `.../data/video_datas`。
- COAST 会把 `.../data/video_datas` 规范化回父级数据目录。
- `UV_CACHE_DIR` 默认就是 `/mnt/csip-500/share/fuyijun/.uv-cache`，通常不需要再改。
- Stage2 全局缓存默认落在 `${COAST_OUTPUT_ROOT}/cache`。
- 如果你想把缓存放到别处，再显式设置 `COAST_CACHE_ROOT`。

GPU 依赖同步：

```bash
UV_TORCH_BACKEND=auto scripts/env/sync_gpu.sh
```

用途：同步当前 COAST 约束下的 GPU 运行时栈，并打印当前 `UV_CACHE_DIR`。

严格 GPU 检查：

```bash
uv run coast doctor --strict-gpu
```

用途：在长跑之前一次性确认 CUDA、`torch`、`vllm`、`flash_attn`、LongCLIP 依赖和本地路径是否齐全。

## 数据与 key 前置检查

结论：先确认 key 集和数据集是一致的，再启动任何正式主线 run。

当前 key 集事实：

- `keys/mevis_v1.txt`：`793` 个论文主线 key
- `keys/mevis_v2.txt`：`869` 个可用 GT key
- 本地 `valid_u` 元数据：`907` 个表达

这里最重要的一条是不变量：

```text
907 表达全集 != MeViS V1 论文 key 集
```

V1 key 校验：

```bash
uv run coast validate-keys --dataset mevis --split valid_u --keys keys/mevis_v1.txt
```

预期摘要：

```text
total=793
metric_ready=793
missing_gt=0
unknown=0
```

V2 key 校验：

```bash
uv run coast validate-keys --dataset mevis --split valid_u --keys keys/mevis_v2.txt
```

预期摘要：

```text
total=869
metric_ready=869
missing_gt=0
unknown=0
```

如果配置要求的 key 文件缺失，`coast run` 会快速失败。
`--ignore-missing-keys` 只应用于 fixture 或临时 smoke，不应进入论文主线命令。

## 推荐运行路径

结论：当前主线建议按“dry-run -> stage1 smoke -> stage2 smoke -> 20 样本 -> full 793”递进，不建议直接跳到 full run。

### 1. dry-run

```bash
uv run coast run --experiment paper/mevis_v1_main --dry-run
```

用途：打印解析后的配置，确认 experiment、dataset、backend 和路径都指向预期值。

继续条件：配置正确，且没有路径/registry 级报错。

### 2. Stage1 smoke

```bash
uv run coast run \
  --experiment paper/mevis_v1_main \
  --stage stage1 \
  --run-id smoke_stage1 \
  --max-samples 1 \
  --ignore-missing-keys
```

用途：只验证 Stage1 规划和 artifact 写出，不触发 Stage2 GPU 路径。

继续条件：

- `artifacts/stage1/` 下出现对应 JSON
- `summary.json` 和 `state.json` 生成正常

### 3. Stage2 GPU smoke

```bash
CUDA_VISIBLE_DEVICES=3 \
COAST_MODEL_ROOT=/mnt/csip-500/share/fuyijun/AI-ModelScope \
COAST_DATA_ROOT=/mnt/csip-500/share/fuyijun/momentSegSa2Va/data \
COAST_LONGCLIP_ROOT=/mnt/csip-500/share/fuyijun/Long-CLIP \
COAST_OUTPUT_ROOT=/mnt/csip-500/share/fuyijun/coast-runs \
uv run coast run \
  --experiment paper/mevis_v1_main \
  --stage stage2 \
  --scoring-mode qframe \
  --backend sa2va \
  --max-samples 5 \
  --run-id mevis_v1_stage2_5samples
```

用途：验证真实 LongCLIP、Sa2VA、SAM2 和评估链路在 GPU 上能跑通。

继续条件：

- `artifacts/stage2/` 正常生成
- `metrics.jsonl`、`state.json`、`summary.json` 都写出
- 没有持续性的 OOM 或 backend 初始化失败

### 4. 20 样本稳定性 run

```bash
CUDA_VISIBLE_DEVICES=3 \
COAST_MODEL_ROOT=/mnt/csip-500/share/fuyijun/AI-ModelScope \
COAST_DATA_ROOT=/mnt/csip-500/share/fuyijun/momentSegSa2Va/data \
COAST_LONGCLIP_ROOT=/mnt/csip-500/share/fuyijun/Long-CLIP \
COAST_OUTPUT_ROOT=/mnt/csip-500/share/fuyijun/coast-runs \
uv run coast run \
  --experiment paper/mevis_v1_main \
  --stage stage2 \
  --scoring-mode qframe \
  --backend sa2va \
  --max-samples 20 \
  --run-id mevis_v1_stage2_20samples
```

用途：在进入 full run 之前，验证缓存、恢复和指标在真实样本规模上仍然稳定。

当前已观察到的 20 样本基线：

```text
J   = 0.6189896605933937
F   = 0.7029785728522996
J&F = 0.6609841167228466
```

继续条件：非缓存和缓存复用结果一致，没有结构性失败。

### 5. full 793-key run

```bash
CUDA_VISIBLE_DEVICES=2 \
COAST_MODEL_ROOT=/mnt/csip-500/share/fuyijun/AI-ModelScope \
COAST_DATA_ROOT=/mnt/csip-500/share/fuyijun/momentSegSa2Va/data \
COAST_LONGCLIP_ROOT=/mnt/csip-500/share/fuyijun/Long-CLIP \
COAST_OUTPUT_ROOT=/mnt/csip-500/share/fuyijun/coast-runs \
uv run coast run \
  --experiment paper/mevis_v1_main \
  --stage stage2 \
  --scoring-mode qframe \
  --backend sa2va \
  --run-id full-mevis-v1 \
  --sam2-parallel-workers -1
```

用途：正式执行完整的 `793` key 主线 run。`--sam2-parallel-workers -1` 自动根据可用 GPU 显存并行 SAM2 传播。

继续条件：run 完成后通过 reports 脚本验收，而不是只看 GPU 是否退出。

### GPU 批量加速

QFrame 打分阶段和 SAM2 传播阶段支持自动 GPU 批量推理：

- **QFrame 批量打分**：当 `scoring_mode=qframe` 且有多个样本缓存未命中时，自动将多样本帧拼合成单个 GPU batch，同时用线程池并行加载 JPEG 和 CLIP 预处理。批次大小由 `scoring_batch_size`（0=自动）和 `scoring_mem_safety_factor`（默认 0.8）控制。
- **SAM2 并行传播**：`--sam2-parallel-workers -1` 自动根据剩余显存计算并行 worker 数（每个 worker ~8GB），用 `ProcessPoolExecutor(spawn)` 同时传播多个视频。

```bash
# 全量运行 + 全部 GPU 优化
uv run coast run --experiment paper/mevis_v1_main --stage stage2 \
  --scoring-mode qframe --sam2-parallel-workers -1

# 手动控制批次/worker 数
uv run coast run --experiment paper/mevis_v1_main --stage stage2 \
  --scoring-mode qframe --sam2-parallel-workers 4
```

相关 config：`scoring_batch_size`、`scoring_mem_safety_factor`、`sam2_parallel_workers`，均在 `RuntimeConfig` 中，可通过 CLI 参数覆盖或写入实验 YAML 的 `runtime:` 块。

## 缓存与恢复语义

结论：当前主线的默认恢复方式是“继续正常运行 + 复用 batch cache”，而不是人工修目录。

### 默认缓存

Stage2 默认开启全局 `batch cache`，阶段顺序固定为：

```text
qframe_scores -> stage1_plans -> clip_masks -> full_masks -> metrics
```

这表示缓存复用是按批阶段推进，不是每个样本自己串行完成全链路。

### 强制重算

```bash
uv run coast run \
  --experiment paper/mevis_v1_main \
  --stage stage2 \
  --scoring-mode qframe \
  --backend sa2va \
  --run-id mevis_v1_refresh \
  --refresh-cache
```

用途：重算当前 run 触及到的缓存条目，并覆盖旧缓存。

### 禁用缓存

```bash
uv run coast run \
  --experiment paper/mevis_v1_main \
  --stage stage2 \
  --scoring-mode qframe \
  --backend sa2va \
  --run-id mevis_v1_no_cache \
  --no-cache
```

用途：完全绕过全局缓存，用于调试缓存污染或确认缓存语义。

### 恢复运行

`retry-mode missing` 的典型用途是：

- run 中途被打断
- 产物已经写出，但 `metrics.jsonl` / `summary.json` / `state.json` 尚未补全
- 需要只补缺失或 `result_only` 样本，而不是整批重算

示例：

```bash
CUDA_VISIBLE_DEVICES=2 \
COAST_MODEL_ROOT=/mnt/csip-500/share/fuyijun/AI-ModelScope \
COAST_DATA_ROOT=/mnt/csip-500/share/fuyijun/momentSegSa2Va/data \
COAST_LONGCLIP_ROOT=/mnt/csip-500/share/fuyijun/Long-CLIP \
COAST_OUTPUT_ROOT=/mnt/csip-500/share/fuyijun/coast-runs \
uv run coast run \
  --experiment paper/mevis_v1_main \
  --stage stage2 \
  --scoring-mode qframe \
  --backend sa2va \
  --run-id full-mevis-v1 \
  --retry-mode missing
```

约束：

- `--retry-mode` 只支持 `--stage stage2`
- 它要求已有同一个 `run-id` 的 `state.json`
- 它要求当前选中的 key 与旧 run 一致

缓存复用是否生效，优先看 `summary.json` 里的这些字段：

- `cache_hits`
- `cache_misses`
- `cache_phase_order`
- `cache_execution`

## 输出产物与验收

结论：一个 run 是否“真的完成”，要看产物自洽性，而不是只看命令是否退出。

核心产物：

- `summary.json`
  - 回答“这次 run 的聚合结果、阶段状态和缓存统计是什么”。
- `state.json`
  - 回答“哪些样本被选中、哪些完成、哪些 skip、每个样本的 metrics 是什么”。
- `metrics.jsonl`
  - 回答“逐样本的持久化指标记录是什么”。
- `logs/run.log`
  - 回答“运行事件、失败原因、repair 事件、缓存事件是什么”。

推荐验收命令：

```bash
uv run python scripts/reports/verify_run.py /path/to/run-dir
```

用途：校验 `summary.json`、`state.json`、`metrics.jsonl`、`logs/run.log` 是否互相一致。

通过信号：

```text
OK
status: complete
```

失败分析命令：

```bash
uv run python scripts/reports/analyze_failures.py /path/to/run-dir
```

用途：分类失败样本、失败阶段、失败类型与错误消息。

通过信号：

```text
OK
no failures
```

如果 run 仍在执行或结构不一致，`verify_run.py` 会把它标成 `incomplete` 或直接列出问题，而不是误报通过。

## 当前经验值与预期

结论：以下数字是当前主线已经观察到的真实事实，可以作为对照基线，但不应被误读成硬阈值。

20 样本基线：

```text
J   = 0.6189896605933937
F   = 0.7029785728522996
J&F = 0.6609841167228466
```

20 样本缓存复用结果与非缓存结果一致。

真实 run 修复 benchmark 摘要：

- `32` 个真实样本子集
- `COAST_STAGE2_REPAIR_WORKERS=1`: `21.09s`
- `COAST_STAGE2_REPAIR_WORKERS=8`: `9.12s`
- 提升约 `2.31x`
- 结果严格一致

更完整说明见 [docs/stage2_repair_benchmark.md](/mnt/csip-500/share/fuyijun/COAST/docs/stage2_repair_benchmark.md)。

这些数字的用途是：

- 判断当前运行是否偏离已知正常区间
- 帮助比较缓存、恢复和修复路径的代价

这些数字**不是**：

- 不可超出的 SLA
- 不随硬件和任务规模变化的绝对时间承诺

## 故障处理原则

结论：当前主线出现问题时，优先做 run 级诊断，不要先手工改 run 目录。

### 缺 GT

先看：

- `summary.json` 中的 `missing_gt`
- `state.json` 中的 `skips`
- `analyze_failures.py` 输出

处理原则：`missing_gt` 属于数据覆盖问题，不应误判成 backend 错误。

### 结果不完整

先看：

- `verify_run.py` 是否标成 `incomplete`
- `state.json` 里是否存在 `result_only`
- `logs/run.log` 是否只缺 repair/metrics 事件

处理原则：优先用 `--retry-mode missing` 恢复，不要手工补写 `summary.json` 或删除产物。

### 缓存疑似脏

先看：

- `summary.json` 里的 `cache_hits` / `cache_misses`
- 复用 run 与非缓存 run 的指标是否一致

处理原则：

- 先尝试 `--refresh-cache`
- 需要彻底隔离时再用 `--no-cache`

### GPU 资源不足

先看：

- `CUDA_VISIBLE_DEVICES` 是否明确指定
- `logs/run.log` 里的失败事件
- 当前机器是否有其他大显存任务

处理原则：COAST 不会自动调 GPU。共享机器上必须把 GPU 选择作为显式前提，而不是隐含假设。

### run-id 管理

不要把多个语义不同的重运行都塞进一个边界不清的 `run-id`。

推荐做法：

- 同一 run 的恢复：复用同一个 `run-id`
- 不同实验语义：新建新的 `run-id`
- 新 `run-id` 可以复用全局缓存，但不应混淆本地 run 产物语义
