# COAST 进展规范

最后更新：2026-05-09

本文档是 COAST 的长期记忆与状态快照。
它只记录已经提交、已经验证、可以被人类和 Agent 直接依赖的事实，不把当前工作区里未提交的实现写成既成事实。

## 当前状态

当前在 `main` 分支上工作。

当前稳定主干链路如下：

```text
MLLM chunker -> QFrame/LongCLIP -> WindowTop-k + score-aware clip sampling -> Stage2 backend clip segmentation -> SAM2 full-video propagation -> J/F/J&F evaluation
```

当前默认论文配置可以概括为：

```text
paper/mevis_v1_main + coast_paper61_7 + qframe + sa2va + sam2
```

这条链路已经具备真实 Stage2 执行、批阶段缓存、恢复运行、运行验收和失败分析能力。

当前还保留一个明确的控制/稳定对照方法：

```text
coast_stable_uniform = 与论文主线相同的 Stage1 选窗逻辑 + uniform clip sampling
```

## 与 US-TSG 的继承边界

结论：US-TSG 是弃用仓库，COAST 是新的主仓库。COAST 的目标不是机械同步 US-TSG 的全部内容，而是继承其中已经被证明有价值的基础能力和基础功能，再按新仓库的边界做清理、重构和取舍。

当前可以把“继承”理解成三层：

### 已稳定继承

- `coast run` 已经承接了 `MLLM chunker -> QFrame/LongCLIP -> Stage1 选窗 -> Sa2VA clip masks -> SAM2 全视频传播 -> MeViS J/F/J&F` 这条论文主线。
- Stage1 已经具备规则拆句、MLLM chunker 结构化拆句、chunker cache、chunker batch precompute、`window_topk`、多子句窗口组搜索、`score`/`uniform` clip 取帧等核心机制。
- 数据集样本已经统一规范到 `dataset/video/exp_id`，并支持 MeViS / DAVIS17 / YouTubeVOS / ReVOS / Long-RVOS 的配置化入口。
- 运行产物已经统一到 `config.resolved.yaml`、`selected_keys.txt`、`state.json`、`metrics.jsonl`、`summary.json`、`logs/run.log` 和 `artifacts/`。
- reports、恢复运行、批阶段缓存和 Web run index 已经围绕这套输出契约成形。

这些内容说明 COAST 已经继承了 US-TSG 最核心的“可复现实验内核”，而不是从零开始的新项目。

### 已保留接口或概念，但尚未完成 COAST 化落地

- `MethodConfig` 保留了 `qframe_use_gumbel`、`qframe_query_aware`、`qframe_multi_res` 等字段，但当前稳定事实只覆盖 `qframe_interp`、`window_topk`、`use_mllm_chunker` 和已验证的主线组合。
- COAST Web 已经有运行列表、状态、失败概览和中英文界面壳层，但还不是 US-TSG `visualize-app` 那种按 sample 深入对照的等价替代物。

这部分不应理解成“同步进度落后”，而应理解成“COAST 还没有把这些旧能力改造成符合新仓库设计的正式能力”。

### 仍未继承，或明确需要重构后再决定是否继承

- Sa2VA scorer、MLLM scorer 以及 US-TSG 中更完整的 QFrame 高级选项。
- wrap-B / `wrap_rvos.py` 这一类“Stage1 选窗 + 外部 RVOS backend + SAM2 传播”的统一对比链路。
- `paper_suite`、nightly/full validation sweep、fixed-key 成套实验编排与统计汇总。
- 与 `visualize-app` 对齐的 sample 级 manifest/export 语义。

### 新近完成的 Stage2 backend 继承

- `backend=lisa` 已经接入 `coast run --stage stage2` 主链路。
- `backend=referdino` 已经接入 `coast run --stage stage2` 主链路，并已在 RTX 5090 (Blackwell, CUDA 12.9) 上通过真实 smoke test 验证。
- 两者都共享现有的 Stage1 选窗、`clip_masks -> full_masks -> metrics` 批阶段缓存、失败恢复、`summary/state` 契约，以及可选的 SAM2 全视频传播。
- 第一版采用外部 runtime 封装，而不是库内直接调用：
  - `lisa` 通过持久 worker 复用外部模型进程。
  - `referdino` 通过批量 predictor subprocess 执行。
- `coast doctor` 现在可以按解析到的 backend 检查 `sa2va` / `lisa` / `referdino` 的本地依赖状态。
- 实验注册表中 3 个 ReferDINO 实验（`backend_referdino_mevis/ytvos/davis`）已从 `pending_migration` 迁移为 `runnable`，位于 `backend_swap` 组。

#### ReferDINO 环境配置要点

ReferDINO 外部仓库 (`../ReferDINO`) 需要在 RTX 5090 + CUDA 12.9 环境下做以下适配：
- PyTorch 需从 `2.7.1+cu128` 升级到 `2.11.0+cu129`（匹配系统 CUDA 12.9）
- MSDA CUDA 扩展需从 `models/GroundingDINO/ops/` 重新编译（`TORCH_CUDA_ARCH_LIST="9.0;12.0"`）
- 需要 `tools/predict_clip.py` 推理入口脚本
- `ms_deform_attn.py` 需要 `describe_msda_runtime()` / `REFERDINO_FORCE_PYTORCH_MSDA` 运行时检测

验证命令：
```bash
uv run coast doctor --backend referdino
```

这里最重要的原则是：

- COAST 只继承 US-TSG 中被验证过、值得长期维护的基础能力。
- COAST 不继承 US-TSG 的历史脚本堆积、本地路径约定和一次性实验组织方式。
- 对于仍有价值但设计过重或耦合过深的能力，COAST 应该重写或重构，而不是照搬。

后续统一路线见 [docs/coast_inheritance_roadmap.md](/path/to/COAST/docs/coast_inheritance_roadmap.md)。

## 稳定能力

### 环境与依赖

结论：COAST 现在把 CPU 安全依赖和 GPU 运行时栈分开管理，GPU 依赖通过 `uv` 脚本化同步。

- GPU 运行时通过 `scripts/env/sync_gpu.sh` 安装，而不是在 README 里散落手工命令。
- `UV_CACHE_DIR` 默认固定为 `/path/to/.uv-cache`，用于承载大型 wheel 缓存。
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
- QFrame 打分阶段支持跨样本 GPU 批量推理，批次大小由 `scoring_batch_size`（0=自动）控制，基于 `src/coast/env/gpu_monitor.py` 的显存监测自动计算。
- SAM2 全视频传播阶段支持多进程并行（`--sam2-parallel-workers -1` 自动模式），每个 worker 独立加载 SAM2 模型并行处理不同视频。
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

### Stage1 clause resolution

结论：Stage1 的 clause-resolution 现在已经从“纯规则拆句”升级为“规则拆句 + MLLM chunker 正式能力”，但只有写进论文主线或 smoke 证据的组合才算稳定主线事实。

- `coast_paper61_7` 默认开启 `use_mllm_chunker=true`，对应论文主线。
- `coast_stable_uniform` 保留相同的 clause-resolution 与选窗逻辑，只把 clip 取帧策略切到 `uniform` 作为控制/稳定对照。
- `force_single_clause=true` 会显式绕过 MLLM chunker，回到规则单子句路径。
- MLLM chunker 默认使用 `qwen3_vl_4b_instruct`，并把 prompt、generation kwargs、sample 上下文和 frame context 一起纳入缓存签名。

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

- `ea1e244`
  - 落地 GPU 批量打分和并行 SAM2 传播。QFrame LongCLIP 评分阶段支持跨样本张量批处理 + 线程池并行图像预处理（~2.8x 加速）；SAM2 全视频传播阶段支持多进程并行执行（~3.5x 加速）。
- `a2a7da3`
  - 修正 GPU 显存估算参数，基于实测校准 per-frame 内存模型（16 MiB / frame），修复自动批次大小过于激进的问题。

如果未来需要回溯“当前主线为什么可信”，优先从这些提交读起，而不是从零碎聊天记录里找答案。

## 已验证证据

### 自动化验证

结论：当前主线的关键能力至少已经被 CLI、chunker、Stage1、评估和 reports 五组测试覆盖。

- `tests/test_cli.py` 覆盖了 Stage2 执行、缓存复用、`retry-mode` 恢复、批量打分路径、并行修复路径。
- `tests/test_chunker.py` 覆盖了 MLLM chunker 的结构化解析、fallback、cache signature、batch precompute 和 refresh 语义。
- `tests/test_stage1.py` 覆盖了 `use_mllm_chunker=true/false`、`force_single_clause=true` 与 Stage1 主线选窗语义。
- `tests/test_evaluation.py` 覆盖了加速评估路径与严格等价校验。
- `tests/test_reports.py` 覆盖了 `verify_run.py`、`analyze_failures.py`、完整 run / 不完整 run / 统计不一致场景。
- `tests/test_gpu_monitor.py` 覆盖了 GPU 显存估算、安全批次大小计算、边界条件。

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

### 真实 793 样本全量基线（GPU 批量优化）

结论：全量 793-key 主线在启用 GPU 批量优化后 **零失败** 完成。

```text
J   = —
F   = —
J&F = 0.611815072002257
```

运行参数：`--scoring-mode qframe --sam2-parallel-workers -1`，单 GPU (RTX 5090)，总耗时 ~2.5h。

### 真实 run 验收

结论：真实恢复 run `full-mevis-v1-gpu2` 已经通过 run 级验收与失败分析。

被验证的真实 run 路径是：

```text
/path/to/coast-runs/paper_mevis_v1_main/full-mevis-v1-gpu2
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

更完整的 benchmark 说明见 [docs/stage2_repair_benchmark.md](/path/to/COAST/docs/stage2_repair_benchmark.md)。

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

- GPU 显存自动监测与批次/worker 数量自动计算已通过 `src/coast/env/gpu_monitor.py` 落地，但跨 GPU 任务分配仍需人工指定 `CUDA_VISIBLE_DEVICES`。
- `retry-mode missing` 已经显著提速，但 worker 数仍是简单的上限策略，不是机器自适应调优。
- Web 观测层已经有 run 级壳层，但 sample 级比对、实验导出和 visualize-app 等价联动尚未完成。

高信号下一步：

1. 把 `mllm chunker + qframe + sa2va + sam2` 主线跑稳到完整 `MeViS V1 793-key`，继续巩固 COAST 当前最可信的核心。
2. 验证 `backend=referdino` 在全量数据集上的指标，完成 `backend_swap` 实验组的正式报告。
3. 以 [docs/coast_inheritance_roadmap.md](/path/to/COAST/docs/coast_inheritance_roadmap.md) 为准，继续继承 scorer（Sa2VA-QA / MLLM）和其余 backend（`mllm-sam2`、`sam3lite`）。
4. 在不破坏 `state.json` / `metrics.jsonl` / `summary.json` / `run.log` 契约的前提下，把 wrap-B、suite 和 sample 级导出逐步 COAST 化。
