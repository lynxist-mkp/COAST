# COAST 进展规范

最后更新：2026-04-30

本文档是 COAST 的长期记忆与状态快照。
它只记录已经提交、已经验证、可以被人类和 Agent 直接依赖的事实，不把当前工作区里未提交的实现写成既成事实。

## 当前状态

当前稳定工作分支是 `feature/stage2-sa2va-sam2`。
这条分支承载的是当前已经验证过的论文主线，而不是实验性的后端集合。

当前稳定主干链路如下：

```text
QFrame/LongCLIP -> Sa2VA clip segmentation -> SAM2 full-video propagation -> MeViS J/F/J&F evaluation
```

当前默认论文配置可以概括为：

```text
paper/mevis_v1_main + qframe + sa2va + sam2
```

这条链路已经具备真实 Stage2 执行、批阶段缓存、恢复运行、运行验收和失败分析能力。

## 稳定能力

### 环境与依赖

结论：COAST 现在把 CPU 安全依赖和 GPU 运行时栈分开管理，GPU 依赖通过 `uv` 脚本化同步。

- GPU 运行时通过 `scripts/env/sync_gpu.sh` 安装，而不是在 README 里散落手工命令。
- `UV_CACHE_DIR` 默认固定为 `/mnt/csip-500/share/fuyijun/.uv-cache`，用于承载大型 wheel 缓存。
- `coast doctor --strict-gpu` 会把 `nvidia-smi`、CUDA 版 `torch`、`torchvision`、`vllm`、`flash_attn`、`ftfy`、`pillow`、`setuptools`、`transformers`、`qwen_vl_utils`、`hydra` 和 `omegaconf` 当作一组完整 GPU 运行时检查项。
- FlashAttention 只允许走官方预编译 wheel 路径；COAST 不会静默回退到源码编译。

### 数据与 key

结论：MeViS 论文 key 集已经冻结，不再以本地全集元数据替代论文协议。

- `keys/mevis_v1.txt` 是当前论文主线使用的冻结 key 集，共 `793` 个 key。
- `keys/mevis_v2.txt` 是当前可用的 MeViS V2 子集，共 `869` 个 key。
- 本地 `video_datas/mevis/valid_u` 元数据总共有 `907` 个表达，但它不是默认论文 key 集。
- `paper/mevis_v1_main` 明确绑定 `keys/mevis_v1.txt`，因此“跑 MeViS V1”在 COAST 里指的是 793-key 协议，而不是 907 表达全集。

### Stage2 批阶段缓存

结论：Stage2 默认开启全局 `batch cache`，缓存执行语义已经从按样本串行切换为按批阶段推进。

当前缓存阶段顺序固定为：

```text
qframe_scores -> stage1_plans -> clip_masks -> full_masks -> metrics
```

- 这不再是旧式的 `score -> clip -> full -> metrics` 单样本链路。
- `summary.json` 会记录 `cache_execution=batch_phases`、`cache_phase_order`、缓存命中/未命中计数，以及各阶段的缓存统计。
- LongCLIP 会在 `qframe_scores` 结束后释放。
- Sa2VA 会在 `clip_masks` 阶段结束后、进入 SAM2 全视频传播前释放。

### 评估、恢复与诊断

结论：当前主线不只是“能跑出 masks”，而是已经具备结果恢复、指标补算、run 验收和失败归因能力。

- 评估侧稳定输出 MeViS `J`、`F`、`J&F`。
- `retry-mode missing` 已经可用，用于恢复 Stage2 中断后缺失或仅产物未补完的样本。
- `retry-mode failed` 也已支持，但当前主线更常用的是 `missing` 恢复路径。
- 运行验收入口是 `scripts/reports/verify_run.py`。
- 失败分析入口是 `scripts/reports/analyze_failures.py`。
- `retry-mode missing` 的 `result_only` 修复路径已经使用 `ProcessPoolExecutor` 并行化，不再是纯串行补指标。

## 最近已落地里程碑

下面这些提交是当前状态文档的时间锚点。

- `847231b`
  - 默认 `uv` 缓存目录迁移到项目存储路径，避免 GPU 依赖缓存落回仓库或临时目录。
- `c64b955`
  - 落地“已评估的 Sa2VA + SAM2 + batch cache”主干，形成当前可运行的 Stage2 基线。
- `8b8157d`
  - 增加 GPU run 诊断与环境回归能力，为 run 验收与故障定位提供统一脚本入口。
- `fbc3de8`
  - 为真实 run 的修复路径加入指标计算加速与 `ProcessPoolExecutor` 并行补算。
- `f2e6fb7`
  - 增加真实 run 修复 benchmark 文档，固化准确性和速度证据。

如果未来需要回溯“当前主线为什么可信”，优先从这些提交读起，而不是从零碎聊天记录里找答案。

## 已验证证据

### 自动化验证

结论：当前主线的关键能力至少已经被 CLI、评估和 reports 三组测试覆盖。

- `tests/test_cli.py` 覆盖了 Stage2 执行、缓存复用、`retry-mode` 恢复和并行修复路径。
- `tests/test_evaluation.py` 覆盖了加速评估路径与严格等价校验。
- `tests/test_reports.py` 覆盖了 `verify_run.py`、`analyze_failures.py`、完整 run / 不完整 run / 统计不一致场景。

### 真实 20 样本基线

结论：20 样本真实运行已经证明“非缓存运行”和“缓存复用运行”在指标上严格一致。

非缓存 20 样本结果：

```text
J   = 0.6189896605933937
F   = 0.7029785728522996
J&F = 0.6609841167228466
```

缓存复用 20 样本结果：

```text
J   = 0.6189896605933937
F   = 0.7029785728522996
J&F = 0.6609841167228466
```

这证明当前 `batch cache` 不会改变指标语义。

### 真实 run 验收

结论：真实恢复 run `full-mevis-v1-gpu2` 已经通过 run 级验收与失败分析。

被验证的真实 run 路径是：

```text
/mnt/csip-500/share/fuyijun/coast-runs/paper_mevis_v1_main/full-mevis-v1-gpu2
```

该 run 是一个 `retry-mode missing` 恢复 run，关键状态如下：

- `stage2_completed = 206`
- `stage2_failed = 0`
- `metrics_count = 206`
- `missing_gt = 0`

验收结果：

- `scripts/reports/verify_run.py` 输出 `OK`
- `scripts/reports/analyze_failures.py` 输出 `no failures`

这说明该恢复 run 在 `summary.json`、`state.json`、`metrics.jsonl` 和 `logs/run.log` 之间是自洽的，而且没有残留失败样本。

### 真实 run 修复 benchmark

结论：真实数据上的 `result_only` 修复路径已经证明并行加速有效且结果严格一致。

基于真实 run 中已完成的 `32` 个样本做子集 benchmark，结果如下：

- `COAST_STAGE2_REPAIR_WORKERS=1`: `21.09s`
- `COAST_STAGE2_REPAIR_WORKERS=8`: `9.12s`
- 速度提升：`2.31x`

准确性校验同时通过：

- `same_keys = true`
- `same_values = true`

更完整的 benchmark 说明见 [docs/stage2_repair_benchmark.md](/mnt/csip-500/share/fuyijun/COAST/docs/stage2_repair_benchmark.md)。

## 当前默认操作约束

结论：当前主线的默认操作方式已经比较清晰，不建议再绕开这些默认约束各自写临时脚本。

- Stage2 默认开启全局 `batch cache`。
- GPU 仍然通过 `CUDA_VISIBLE_DEVICES` 手工指定；COAST 还不会自动挑空闲 GPU。
- 恢复运行优先使用正常的 `coast run` 命令，而不是手改 run 目录。
- 运行验收优先使用 `scripts/reports/verify_run.py`。
- 失败定位优先使用 `scripts/reports/analyze_failures.py`。
- 论文主线默认以 `paper/mevis_v1_main` 为入口，不要把 ad-hoc 数据子集误当作主线基准。

## 已知限制与下一步

结论：当前主线已经具备稳定论文复现基础，但仍有明确边界。

已知限制：

- GPU 选择仍需人工管理，当前没有内建的调度或资源仲裁能力。
- `retry-mode missing` 已经显著提速，但 worker 数仍是简单的上限策略，不是机器自适应调优。
- 当前文档只覆盖已提交能力；Web 观测层仍在规划或局部实现中，不纳入本状态文档的事实区。

高信号下一步：

1. 跑稳完整 `MeViS V1 793-key` 主线，而不是继续堆叠新后端。
2. 在主线稳定后补更多 scorer/backend/budget 消融实验。
3. 继续改进修复路径的并发自适应与真实大样本吞吐。
4. 在不破坏当前 reports 语义的前提下，再推进 Web 观测层。
