# COAST 能力继承与重构路线图

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不回退 COAST 当前稳定主线的前提下，把 US-TSG 中真正高价值、可复现、可维护的基础能力分阶段继承到 COAST，并明确哪些能力应该重构后进入、哪些能力不再继承。

**Architecture:** 以 COAST 现有的 typed config、统一数据样本、`coast run` 输出契约、batch-phase cache、reports 和 Web run index 为内核；继承工作按“先保住已验证主线，再继承基础能力，再扩展正式功能，再补实验编排和观测层”的顺序推进。不要把 US-TSG 的历史脚本、临时路径和一次性实验目录原样搬进来。

**Tech Stack:** Python 3.11, `uv`, COAST CLI/config system, LongCLIP/QFrame, Qwen3-VL, Sa2VA, SAM2, FastAPI/Jinja, pytest.

---

## 规划前提

- 本路线图只把当前仓库检查得到的事实当作起点，不把 `US-TSG` 中“曾经跑过”的所有东西直接视为 COAST 的待继承范围。
- 每一阶段都必须保护 COAST 当前四个稳定契约：`state.json`、`metrics.jsonl`、`summary.json`、`logs/run.log`。
- 如果某个 US-TSG 功能在验证后发现收益弱、复杂度高或与 COAST 的 clean-kernel 目标冲突，应当显式下线对应配置项，而不是长期保留“假接口”。
- 判断标准不是“US-TSG 里有没有”，而是“它是不是 COAST 需要长期维护的基础能力或基础功能”。

## 当前继承盘点

### 已经可依赖的 COAST 内核

- `src/coast/config/__init__.py`
  - typed config、experiment/method/dataset/backend 解析、环境变量路径规范化。
- `src/coast/datasets/__init__.py`
  - 统一 sample schema、split alias 解析、key 过滤、dataset asset 检查。
- `src/coast/methods/stage1.py`
  - 规则拆句、MLLM chunker、QFrame 打分驱动的 Stage1 产物、`window_topk`、多子句窗口组搜索。
- `src/coast/methods/mllm_chunker.py`
  - 结构化 clause 输出、规则 fallback、稳定 cache signature、batch precompute。
- `src/coast/segmentation/sa2va.py`
  - 稳定的 Sa2VA clip segmentation。
- `src/coast/segmentation/backends/`
  - `lisa.py` — LISA 外部后端 (持久 worker)
  - `referdino.py` — ReferDINO 外部后端 (subprocess)
  - `common.py` — 子进程/帧转储/环境变量共享基础设施
- `src/coast/segmentation/sam2.py`
  - clip mask 到全视频 mask 的传播。
- `src/coast/cli/__init__.py`
  - `coast run/doctor/sweep/analyze/export-keys/validate-keys/web` 主入口。
- `src/coast/cache.py`
  - batch-phase cache 指纹与缓存复用。
- `src/coast/reports/*`
  - run 验收与失败分析。
- `src/coast/web/*`
  - run 级 Web 观察层。

### 当前最明显的继承缺口

- `qframe_use_gumbel`、`qframe_query_aware`、`qframe_multi_res` 已进入 config/cache 指纹，但当前主代码没有把它们做成等价可运行能力。
- `build_segmenter()` 现已支持 `sa2va`、`lisa`、`referdino` 三个后端。
- COAST 还没有 `wrap_rvos`/wrap-B 这类”统一外部 RVOS backend 对比链路”（`backend_swap` 实验组已通过 experiment registry 部分覆盖）。
- COAST 还没有承接 `paper_suite`、nightly sweep、baseline-vs-two-stage 这类成套实验编排。
- COAST Web 还没有 sample 级 manifest/comparison 输出契约。

## 继承原则

### 继承什么

- 已经在 US-TSG 中被长期使用、被实验验证、并且能提升 COAST 核心复现与研究效率的基础能力。
- 能抽象成稳定接口、配置、测试和文档的正式功能。
- 能与 COAST 当前输出契约兼容的运行、评估、恢复、导出和观察能力。

### 不继承什么

- 一次性实验脚本的目录组织方式。
- 本地路径、机器状态、临时环境变量约定。
- 没有测试、没有稳定协议、收益不确定但维护成本很高的历史实现。

### 以什么方式继承

- 优先保留“能力语义”，而不是保留“旧文件形状”。
- 优先落到 COAST 的 typed config、CLI、tests、reports 和 Web 体系中。
- 对旧能力先做取舍判断，再决定是重写、裁剪接入，还是放弃继承。

## 阶段顺序

### Task 1: 清理边界，先确认 COAST 是新主仓库

**Files:**
- Modify: `docs/progress.md`
- Modify: `docs/coast_inheritance_roadmap.md`
- Modify: `README.md`
- Test: docs review only

- [x] **Step 1: 把“当前稳定事实”与“计划继承能力”分开**

动作：
- 保持 `docs/progress.md` 只写已提交、已验证的事实。
- 在 `docs/coast_inheritance_roadmap.md` 维护继承阶段、依赖和退出条件。
- 把 README 中可能引起误解的仓库定位和主干能力描述改成和 `progress.md` 一致。

完成标准：
- 读者能一眼区分“现在能跑的东西”和“未来要补的东西”。
- 不再出现“配置里有这个字段，所以功能就算已经继承”的写法。

- [x] **Step 2: 建立长期继承准则**

准则：
- COAST 只吸收 `US-TSG` 中能解释清楚、能测试、能复跑、能写进统一输出契约的能力。
- shell suite、一次性实验目录、硬编码路径只能转化为 config/CLI/test/doc 后才能进入 COAST。
- 每继承一个能力，都必须补上它的最小 regression test 和文档入口。

### Task 2: 继承 Stage1 的基础能力，但按 COAST 方式重构

**Files:**
- Modify: `src/coast/methods/chunking.py`
- Modify: `src/coast/methods/mllm_chunker.py`
- Modify: `src/coast/methods/stage1.py`
- Modify: `src/coast/config/__init__.py`
- Modify: `src/coast/cli/__init__.py`
- Modify: `src/coast/cache.py`
- Create: `tests/test_chunker.py`
- Modify: `tests/test_stage1.py`
- Modify: `docs/mainline.md`
- Modify: `docs/progress.md`

- [x] **Step 1: 把 MLLM chunker 从“配置字段”升级为真实能力**

范围：
- 实现结构化 clause 输出，至少包含 `clause_text`，并为后续 motion-aware 预留 `target_entity`、`motion` 字段。
- 支持解析失败时回退到规则拆句或单子句。
- 把 chunker cache 设计成和 sample/context/prompt/generation kwargs 绑定的稳定签名，而不是临时文件命名。

退出条件：
- `use_mllm_chunker=true` 时，代码路径和 `false` 时确实不同。
- chunker 行为被单测覆盖，且 cache 命中不改变语义。

- [x] **Step 2: 补齐 Stage1 输入表达与窗口策略的最小等价面**

范围：
- 明确 `mosaic_size/mosaic_mode/mosaic_radius` 在真实 scorer 路径中的约束。
- 决定 `hybrid` 是否值得保留；若不保留，就从 config/doc 中删掉相关暗示。
- 明确 `clip_sampling=score` 的地位：主线默认、实验选项，还是仅限特定协议。

退出条件：
- `docs/mainline.md` 只保留当前主线真正推荐的 Stage1 组合。
- `tests/test_stage1.py` 覆盖至少一条多子句、带窗口组、带 score-aware sampling 的回归样例。

### Task 3: 继承 Stage1 scorer，而不是只保留 QFrame 一条路

**Files:**
- Create: `src/coast/scoring/sa2va.py`
- Create: `src/coast/scoring/mllm_base.py`
- Modify: `src/coast/scoring/qframe.py`
- Modify: `src/coast/scoring/__init__.py`
- Modify: `src/coast/cli/__init__.py`
- Modify: `src/coast/config/__init__.py`
- Modify: `src/coast/cache.py`
- Create: `tests/test_scoring_sa2va.py`
- Create: `tests/test_scoring_mllm_base.py`
- Modify: `tests/test_qframe.py`
- Modify: `docs/mainline.md`
- Modify: `docs/progress.md`

- [ ] **Step 1: 明确 QFrame 高级选项是实现还是下线**

动作：
- 对 `qframe_use_gumbel`、`qframe_query_aware`、`qframe_multi_res` 做二选一。
- 要么补成真实行为并纳入测试。
- 要么从 `MethodConfig`、cache identity、文档说明里移除，避免死字段长期污染继承判断。

退出条件：
- `MethodConfig` 中不再保留没有任何运行语义的 QFrame 标志位。

- [ ] **Step 2: 补 Sa2VA scorer 和 MLLM scorer**

范围：
- Sa2VA scorer 对齐 US-TSG 中“Stage1 用模型直接打时间分数”的路径。
- MLLM scorer 对齐单图/multi-image 两种入口，并统一 generation kwargs 过滤与分数解析。

退出条件：
- `coast run --stage stage1` 不再只有 `fake` / `from-json` / `qframe` 三条 scorer 路径。
- 新 scorer 都有 smoke-level 回归测试。

- [ ] **Step 3: 再决定 motion-aware 是否进 COAST**

动作：
- 先依赖结构化 MLLM chunker。
- 只在有明确验证收益、且导出/可视化需求成立时再引入 `entity/motion/fused` score maps。
- 如果收益不稳定，就在 COAST 中把它归类为实验分支，而不是默认继承目标。

### Task 4: 继承 Stage2 backend 能力，但不继承旧耦合方式

**Files:**
- Modify: `src/coast/segmentation/__init__.py`
- Possibly create: `src/coast/segmentation/backends/__init__.py`
- Create: `src/coast/segmentation/backends/mllm_sam2.py`
- Create: `src/coast/segmentation/backends/lisa.py`
- Create: `src/coast/segmentation/backends/referdino.py`
- Create: `src/coast/segmentation/backends/sam3lite.py`
- Modify: `src/coast/cli/__init__.py`
- Modify: `src/coast/models.py`
- Modify: `configs/backend/*.yaml`
- Create: `tests/test_backends.py`
- Modify: `docs/adding_backend.md`
- Modify: `docs/progress.md`

- [ ] **Step 1: 先做内部 backend，再做外部 wrapper**

当前状态：
- `sa2va` ✓ 已完成
- `lisa` ✓ 已完成（持久 worker 模式）
- `referdino` ✓ 已完成（subprocess 模式），已在 RTX 5090 上验证
- `mllm-sam2` ○ 待实现
- `sam3lite` ○ 待实现

原因：
- `lisa` / `referdino` 已优先完成，因为它们复用 COAST 现有缓存和 SAM2 链路。
- `mllm-sam2` 和 `sam3lite` 排后。

- [ ] **Step 2: 统一 backend 契约**

契约要求：
- 输入：clip frames、text、必要的 runtime config。
- 输出：clip masks、可选文本结果、warnings、可选中间元数据。
- 不允许某个 backend 绕开 `StageTwoResult`、`summary.json` 或 metrics 追加逻辑直接各写各的目录。

- [ ] **Step 3: 为每个 backend 设定最小验证级别**

最小验证：
- dry-run config resolution
- runtime dependency error surface
- 1-sample smoke
- Stage2 result schema round-trip

### Task 5: 继承 wrap-B / wrap_rvos 的能力语义，而不是照搬旧脚本

**Files:**
- Create: `src/coast/cli/wrap_rvos.py`
- Modify: `src/coast/cli/__init__.py`
- Create: `src/coast/wrap_b/__init__.py`
- Create: `src/coast/wrap_b/state.py`
- Create: `src/coast/wrap_b/metrics.py`
- Create: `tests/test_wrap_rvos.py`
- Create: `docs/wrap_b.md`
- Modify: `docs/progress.md`

- [ ] **Step 1: 定义 COAST 版本的 wrap-B 输出契约**

要求：
- 保留 US-TSG 的核心价值：固定 selected keys、断点续跑、持续刷新聚合指标、backend 间可比。
- 但输出命名与目录结构应与 COAST 统一，不再额外挂一套临时 JSON 旁路。

- [ ] **Step 2: 先打通一个 cost-matched baseline**

推荐先实现：
- `uniform_prompt` baseline
- `two_stage` 主链路

暂缓：
- 一次性把所有 baseline mode 都搬进来。

- [ ] **Step 3: 用 fixed-key protocol 收口**

退出条件：
- wrap-B 能用和 `paper/mevis_v1_main` 同源的 selected keys 跑出可复现对比。
- state/metrics 在中断后可恢复，且不会和 `coast run` 的主线产物语义打架。

### Task 6: 继承实验能力，但重组为 COAST 套件

**Files:**
- Modify: `configs/experiment/paper/*.yaml`
- Modify: `configs/sweeps/*.yaml`
- Create: `scripts/launch/paper_suite_*.sh`
- Create: `scripts/launch/wrap_b_*.sh`
- Create: `scripts/reports/export_paired_report.py`
- Create: `tests/test_reports_suite.py`
- Modify: `docs/mainline.md`
- Create: `docs/experiments.md`

- [ ] **Step 1: 固定主线协议**

动作：
- 明确 `MeViS V1`、`MeViS V2`、`DAVIS17 val` 的命名与 key 文件口径。
- 把主线 experiment、固定子集 experiment、sweep experiment 分开，避免一个 YAML 同时承担三种语义。

- [ ] **Step 2: 迁移最有价值的三类 suite**

优先级：
1. mainline paper suite
2. baseline-vs-two-stage
3. nightly/frame-budget/window sweep

- [ ] **Step 3: 统一结果汇总格式**

要求：
- 成对比较报告、bootstrap CI、关键回归样本列表都要落到 COAST 自己的 reports 目录和脚本中。
- 不再依赖外部 notebook 或 visualize-app 目录中的旁路脚本。

### Task 7: 继承观察与导出需求，但用 COAST 的产品形态落地

**Files:**
- Modify: `src/coast/web/indexing.py`
- Modify: `src/coast/web/routes.py`
- Modify: `src/coast/web/viewmodels.py`
- Modify: `src/coast/web/templates/*`
- Modify: `src/coast/web/static/app.js`
- Create: `src/coast/export/manifest.py`
- Create: `tests/test_web_compare.py`
- Modify: `docs/web/web_prd.md`
- Modify: `docs/web/todolist.markdown`
- Modify: `docs/progress.md`

- [ ] **Step 1: 先统一 manifest/export 语义**

要求：
- sample 级产物必须能表达：selected clip、候选窗、score maps、预测 mask、GT、失败原因。
- manifest 必须由 COAST 直接生成，而不是依赖后处理脚本拼接。

- [ ] **Step 2: 再扩 Web 到 sample 深度**

优先级：
1. run 详情增强
2. sample 列表与过滤
3. sample compare/failure detail
4. selected-key 精确重跑入口

- [ ] **Step 3: 明确与 visualize-app 的关系**

决策：
- 要么提供稳定兼容的导出层。
- 要么把 COAST Web 做成自足工具，不再追求完全兼容。

### Task 8: 最后做清理、验证和不继承项收口

**Files:**
- Modify: `README.md`
- Modify: `docs/setup.md`
- Modify: `docs/mainline.md`
- Modify: `docs/adding_backend.md`
- Modify: `docs/adding_dataset.md`
- Modify: `tests/*`

- [ ] **Step 1: 删除误导性配置和陈旧文案**

候选：
- 没有真实运行语义的 flags
- 只存在于旧实验但不打算在 COAST 维护的路径
- 与 `progress.md` 相矛盾的 README 说法

- [ ] **Step 2: 跑完整验证矩阵**

至少包括：
- `pytest`
- `uv run coast doctor --mock`
- `uv run coast run --experiment paper/mevis_v1_main --dry-run`
- 每个新增 scorer/backend 的最小 smoke
- reports 和 Web 的 regression tests

- [ ] **Step 3: 最终收口**

完成标准：
- `docs/progress.md` 能准确描述当前稳定事实。
- `README.md` 只暴露真实主线和真实支持面。
- COAST 对 US-TSG 的能力继承不再依赖口头记忆，而是依赖可执行文档、测试和统一输出契约。

## 执行建议

推荐按下面顺序推进，而不是并行乱扩：

1. `Task 1`
2. `Task 2`
3. `Task 3`
4. `Task 4`
5. `Task 5`
6. `Task 6`
7. `Task 7`
8. `Task 8`

其中真正的里程碑节点只有四个：

1. Stage1 真正完成“配置字段 -> 可运行能力”的转换。
2. `backend=sa2va` 之外至少再落一个真实可跑 backend。
3. wrap-B 与 suite 进入 COAST 正式输出契约。
4. Web/sample/export 形成闭环，README 与 progress 文档一起收口。
