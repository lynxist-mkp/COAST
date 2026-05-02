# COAST Web 产品需求文档

最后更新：2026-04-30

## 1. 文档目标

本文档定义 COAST Web v1 的产品需求。该产品是一个基于 FastAPI 的单服务 Web 应用，用于为 COAST 提供统一的实验观测、结果对比、失败分析和样例审查入口。

本 PRD 的定位是：

- 以观测为先，而不是实验执行平台。
- 对 run 产物只读。
- 只对人工审查元数据可写。
- 面向单用户、本地或内网使用，不引入账号体系。
- 覆盖所有 COAST runs，而不是只服务 `paper/mevis_v1_main`。
- 首版实现优先围绕当前已稳定的 Stage2 主线，以及现有 CLI 报表与校验逻辑展开。

## 2. 背景

COAST 已经具备稳定的 run 目录结构、阶段日志、评估结果和基础报表能力。当前 CLI 已经可以完成实验启动、run 验收、失败分析和摘要查看，但日常使用仍存在以下问题：

- 用户需要手工进入目录查看 `summary.json`、`state.json`、`metrics.jsonl` 和 `logs/run.log`。
- 多个 run 之间的指标、缓存复用和失败构成缺少统一对比入口。
- 失败样例和缺失 GT 样例可以从 CLI 发现，但缺少统一的下钻和审查工作台。
- 样例级人工复查没有稳定的备注、标记和复查队列承载面。

因此需要一个独立于主 COAST 开发环境的 Web 层，把现有 run 产物和报表逻辑组织成可直接使用的观察与审查界面。

## 3. 产品目标

### 3.1 核心目标

- 让用户不进入 run 目录也能判断一个 run 是否在运行、是否完整、问题出在哪里。
- 让用户可以对两个或多个 run 做指标、完成度、缓存和失败结构对比。
- 让用户可以从 run 级问题快速下钻到样例级问题。
- 让用户可以在样例页完成“看产物 -> 看日志 -> 做审查标注”的闭环。

### 3.2 成功标准

- 用户无需手工翻目录即可判断 run 的执行状态和健康情况。
- 用户可直接在 Web 中比较关键指标、失败类型和缓存复用差异。
- 用户可以从失败汇总进入具体样例并完成审查记录。
- 用户可导出 run 摘要、对比结果和审查记录。

## 4. 范围与非目标

### 4.1 范围

- 所有 COAST run 的统一列表和索引。
- 单 run 详情查看。
- 多 run 结果对比。
- 失败与异常样例聚合分析。
- 样例级产物预览与人工审查。
- 摘要、对比和审查记录导出。

### 4.2 非目标

- 不负责启动、停止、重跑或重试实验。
- 不承载 CLI 执行入口，不直接调用重跑、修复、删除等动作。
- 不做多人协作、账号、权限、审批和流转。
- 不修改原始 run 目录中的任何实验产物。
- 不要求首版从一开始做前后端分离部署。

## 5. 目标用户与使用场景

### 5.1 目标用户

- COAST 的单人维护者。
- 日常实验操作者。
- 需要做失败归因和样例复查的研发人员。

### 5.2 典型场景

1. 观察某个 run 是否仍在运行，最近进展到哪个阶段，缓存是否生效。
2. 对比多个 run 的 `J`、`F`、`J&F`、`metrics_count`、`missing_gt`、阶段失败数和缓存统计。
3. 浏览某个 run 的异常列表，快速定位高频失败类型和失败样例。
4. 打开某个样例，联动查看元信息、产物、日志和评估结果。
5. 为样例添加备注、标签、复查状态和收藏标记，并导出审查结果。

## 6. 产品形态与系统边界

### 6.1 交付形态

- 服务形态为 FastAPI 单体 Web。
- 页面和 API 由同一服务提供。
- 首版不要求前后端分离部署，但 API 契约应保持稳定，便于未来拆分。

### 6.2 数据边界

系统只处理两类数据面：

1. `run artifacts`
   - 来源于 COAST run 目录。
   - 只读。
   - 用于状态判断、指标展示、失败分析和产物预览。

2. `review data`
   - 由 Web 自身管理。
   - 可写。
   - 用于备注、标签、复查状态、收藏和复查队列。

### 6.3 部署边界

- Web 服务运行在独立环境。
- 服务必须可以在无 GPU 的机器上启动。
- 服务不依赖主 COAST GPU 运行时即可提供页面和索引能力。

## 7. 信息架构

Web v1 围绕 6 个顶层视图组织：

- `Runs`
- `Run Detail`
- `Compare`
- `Failures`
- `Reviews`
- `Sample Review`

默认主导航路径为：

`Runs -> Run Detail -> Sample Review`

其中：

- `Runs` 是默认首页，不做 landing page。
- `Compare` 和 `Failures` 是分析入口，不承担首页职责。
- `Reviews` 是全局审查 inbox，用于跨 run 浏览样例、队列和审查状态。
- `Sample Review` 是单样例工作台，用于从 run、failure 或 review inbox 下钻后完成具体审查。

## 8. 状态模型与真相源

### 8.1 基本原则

Web 不定义脱离 COAST CLI 的新执行真相模型。run 状态和失败语义应直接继承现有报表逻辑。

### 8.2 真相源

Web 依赖以下现有能力与文件作为状态和数据基础：

- `verify_run`：run 完整性和校验状态真相源。
- `analyze_failures`：失败聚合和失败记录真相源。
- `summary.json`
- `state.json`
- `metrics.jsonl`
- `logs/run.log`

Web 的任何状态、指标和失败分类都应尽量能追溯到上述逻辑或文件。

### 8.3 RunStatus

PRD 中定义以下产品展示状态枚举：

- `运行中`
- `已完成`
- `不完整`
- `异常/有问题`

说明：

- `已完成` 应以 `verify_run` 判定为 `complete` 为基础。
- `不完整` 应以 `verify_run` 判定为 `incomplete` 为基础。
- `运行中` 用于 run 已被发现，但当前仍处在执行过程、尚未形成最终完成态的场景。
- `异常/有问题` 用于存在缺文件、字段不一致、统计异常、失败高发或其他 issue 的 run 展示态。

Web 可以对底层校验结果做面向用户的映射，但不能改变底层真相。

### 8.4 ReviewStatus

人工审查状态独立于执行状态，至少包含以下枚举：

- `待审查`
- `已审查`
- `待复查`

ReviewStatus 只属于 Web 的 review data，不属于 run 执行真相。

## 9. 数据模型与稳定接口概念

首版无需在 PRD 中定义完整 wire schema，但需要明确以下稳定后端概念。

### 9.1 RunSummary

`RunSummary` 表示 run 在列表和详情中的聚合结构，至少包含：

- 标识信息：`experiment`、`run_id`、`run_dir`
- 配置维度：`stage`、`backend`、`scoring_mode`、`method`
- 聚合指标：`J`、`F`、`J&F`、`metrics_count`
- 完成度：`selected_count`、`completed_count`、`skips_count`、`missing_gt`
- 缓存概况：`cache_hits`、`cache_misses`、阶段级缓存统计
- 校验结果：`RunStatus`、`issues[]`
- 基本时间信息：创建或最近更新时间

### 9.2 Run Event Summary

用于承载 `run.log` 的摘要，至少包含：

- `event_counts`
- `stage_start`
- `stage_end`
- `cache_counts`
- `cache_stage_counts`
- `cache_stage_kind_counts`
- `sample_failed_by_stage`
- `sample_failed_by_error`
- `sample_skipped_by_reason`

### 9.3 FailureRecord

`FailureRecord` 是失败列表与失败下钻的标准化记录，至少包含：

- `sample_key`
- `stage`
- `failure_kind`
- `reason`
- `error_type`
- `error_message`
- 关联的 `run_id` 或 `run_dir`

该结构应尽量直接复用 `analyze_failures` 的口径，而不是重新发明分类体系。

### 9.4 ReviewRecord

`ReviewRecord` 是 Web 写入的人工审查对象，至少包含：

- `sample_key`
- 可选关联：`experiment`、`run_id`
- `review_status`
- `tags[]`
- `note`
- `bookmarked`
- `updated_at`

### 9.5 读写约束

- run artifacts 一律只读。
- review data 一律保存在独立本地数据目录。
- review data 不进入 run 目录。
- 首版不强制 DB-first，但存储和 API 设计不能阻碍后续迁移到正式数据库。

## 10. 功能需求

### 10.1 Runs

#### 目的

提供所有 COAST runs 的统一入口和快速筛查面。

#### 必须展示的数据

- `RunStatus`
- `experiment`
- `run_id`
- `stage`
- `backend`
- `scoring_mode`
- 关键指标：`J`、`F`、`J&F`
- 完成度和失败摘要
- 缓存摘要
- 最近更新时间或最近事件时间

#### 核心动作

- 按 experiment、stage、backend、scoring mode、时间范围、状态过滤
- 排序
- 进入 Run Detail
- 选择多个 run 进入 Compare

#### 默认布局偏好

- 采用 table-first 布局。
- 不以卡片墙作为默认主视图。
- 状态、指标、失败摘要和缓存摘要应支持一屏扫描。

### 10.2 Run Detail

#### 目的

承载单 run 的完整观测信息，并作为下钻到失败和样例的主入口。

#### 必须展示的数据

- run 概要和配置维度
- `RunStatus` 和 issue 列表
- 完成度信息
- 指标摘要
- 阶段进度或阶段边界信息
- 缓存统计
- 日志摘要
- 失败与异常摘要
- 样例列表或进入样例列表的入口

#### 核心动作

- 查看 issue 明细
- 查看失败列表
- 跳转到 Failures
- 打开某个样例进入 Sample Review
- 导出当前 run 摘要

#### 默认布局偏好

- 顶部为 run 概要和状态。
- 中部为进度、缓存和日志摘要。
- 下部为失败和样例下钻区域。

### 10.3 Compare

#### 目的

支持两个或多个 run 的横向比较。

#### 必须展示的数据

- `J`、`F`、`J&F`
- `metrics_count`
- `selected_count`
- `completed_count`
- `missing_gt`
- 阶段失败数
- `sample_repair_failed`
- 缓存命中和未命中

#### 核心动作

- 选择 2 个或多个 runs
- 比较关键指标和失败结构
- 识别缓存差异和完成度差异
- 导出对比结果

#### 默认布局偏好

- 采用 table/diff-first 布局。
- 以字段对齐和差异高亮为主。
- 不以卡片比较作为主要形态。

#### 比较约束

- 当 stage、backend 或 scoring mode 不一致时，页面应明确提示这些 run 仅供参考比较。
- 不得把不可直接比较的结果伪装成同口径比较。

### 10.4 Failures

#### 目的

统一浏览失败、跳过和异常样例，作为问题定位入口。

#### 必须展示的数据

- `FailureRecord` 列表
- 按 stage 的失败分布
- 按 failure kind 的分布
- 按 reason 的分布
- 按 error type 的分布

#### 核心动作

- 按 run、stage、failure kind、reason、error type 过滤
- 分组查看失败列表
- 进入相关 run
- 打开某个失败样例进入 Sample Review

#### 默认布局偏好

- 以列表、分组和筛选器为主。
- 默认优先暴露高频和高风险异常，而不是平铺全部样例。

### 10.5 Sample Review

#### 目的

提供样例级产物审查和人工标注工作台。

#### 必须展示的数据

- 样例元信息：`dataset`、`video`、`exp_id`、文本描述等
- 关联产物：stage1 产物、clip masks、full masks、评估结果
- 该样例的 metrics
- 该样例的日志上下文
- 当前 `ReviewRecord`

#### 核心动作

- 内嵌预览关键产物
- 查看样例日志上下文
- 添加或编辑备注
- 设置 `ReviewStatus`
- 添加标签
- 收藏或加入复查队列
- 快速跳转上一个或下一个样例

#### 默认布局偏好

- 必须支持 embedded artifact preview，而不只是文件链接。
- 元信息、产物预览、日志和审查表单应支持联动查看。

### 10.6 Reviews

#### 目的

提供覆盖所有已索引样例的全局审查 inbox，并承载 review queue、bookmark 和 review status 的跨 run 浏览入口。

#### 必须展示的数据

- `run_path`、`run_id`、`sample_key`
- `dataset`、`video`、`exp_id`、`sentence`
- `review_status`
- `bookmarked`
- `queued_for_review`
- `tags`
- `updated_at`
- `has_failure`
- `has_metrics`

#### 核心动作

- 按 run、review status、queue、bookmark、tag 和文本搜索过滤样例
- 服务端分页浏览所有已索引样例
- 在列表内快速修改 `review_status`、`bookmarked` 和 `queued_for_review`
- 从列表进入单个样例的 `Sample Review`
- 导出当前筛选下的审查记录

#### 默认布局偏好

- 以列表和筛选器为主，而不是卡片工作台。
- 默认优先暴露复查队列；若无队列，再回退到全部样例视图。

### 10.7 导出

系统应支持导出：

- 单 run 摘要
- 多 run 对比结果
- 审查记录

首版导出约束固定为：

- 仅支持 `CSV`
- 导出对象包括 `Run Detail` 的 run 摘要、`Compare` 的对比矩阵、`Reviews` 的审查记录，以及 `Failures` 的 records CSV
- 不支持样例二进制产物导出
- 不支持 `JSON` 或前端异步导出

导出能力以只读分析结果和 review data 为主，不触发任何实验执行行为。

## 11. 数据来源与存储策略

### 11.1 主要 run 数据来源

Web 需要直接读取以下运行产物：

- `summary.json`
- `state.json`
- `metrics.jsonl`
- `logs/run.log`
- `selected_keys.txt`
- `samples.csv`
- `artifacts/`

当前主线默认索引根目录与 CLI 主线文档保持一致：

- 默认 `COAST_OUTPUT_ROOT` 为 `/mnt/csip-500/share/fuyijun/coast-runs`
- 如果环境变量显式设置了 `COAST_OUTPUT_ROOT`，Web 应优先使用显式值

### 11.2 与现有报表逻辑的关系

Web 不应重复实现底层验收逻辑，而应直接建立在现有报表逻辑之上，至少包括：

- run 验收
- 失败样例分析
- 运行摘要

目标是保证 Web 和 CLI 在状态、失败和指标口径上保持一致，避免出现双重真相源。

### 11.3 审查数据存储策略

- 审查数据存储在 Web 独立本地数据目录。
- 存储内容包括备注、标签、审查状态、收藏和复查队列状态。
- 不污染 `runs/<experiment>/<run_id>/` 下的原始产物。
- 首版可以采用本地结构化存储，但 API 应保持后续迁移空间。

## 12. 索引、缓存与性能行为

### 12.1 发现与索引策略

- Runs 主列表不能依赖页面级全量文件系统扫描。
- 系统应有后台索引器，周期性扫描配置的输出根目录，并将索引结果写入本地 JSON 快照缓存。
- 快照缓存应按 `output_root` 隔离，存放在 Web 本地缓存目录中，而不是写回 run 目录。
- 页面请求只读取最近一次完成的快照，避免请求路径触发全量重扫。
- 页面主要读取索引结果和缓存数据。
- 单 run 详情和样例详情按需读取原始文件。

### 12.2 读取策略

- 对大日志和大目录采用“摘要优先、明细按需”的读取策略。
- 列表页优先返回 run 级摘要，而不是在首屏加载明细事件流。
- 样例页仅按需加载当前样例相关产物和日志片段。

### 12.3 不完整 run 的可见性

- 如果某个 run 目录不完整，系统仍应尽量展示已可读部分。
- 不应因为缺失单个文件就让整条 run 从列表中消失。

## 13. 非功能需求

### 13.1 性能

- Runs 列表在大 run 根目录下也应保持可接受响应时间。
- 单 run 详情应优先返回概要、状态和摘要信息。
- 样例审查时，产物加载应具有局部性，避免一次性拉取整个 artifacts 树。

### 13.2 可用性

- 文案应沿用 COAST 的实验概念，不引入通用 BI 术语。
- 默认视图应优先服务“看 run -> 查问题 -> 看样例”的主路径。
- 页面需要清晰区分执行状态与人工审查状态。
- Web 默认语言为中文，允许通过 `lang=zh|en` 切换语言，并保留用户上次选择。

### 13.3 可靠性

- 原始实验产物永远不可被 Web 修改。
- 任何展示值都应尽量可追溯到具体 artifact 文件或现有报表逻辑。
- 当统计口径不一致、产物缺失或 run 未完成时，应给出明确提示。

### 13.4 维护性

- 后端接口应保持稳定，便于未来拆出独立前端。
- run 目录解析逻辑应尽量复用或对齐现有 COAST reports 逻辑。
- review data 的存储方式不应把系统锁死在某种无法迁移的实现上。

### 13.5 环境约束

- 服务可在无 GPU 环境运行。
- 文件系统访问必须受控，不能长期阻塞请求线程。
- 服务应与主 COAST GPU 开发环境解耦。

## 14. 验收场景

当以下用户任务均能完成时，Web v1 可视为满足本 PRD：

1. 用户无需手工打开 artifact 文件即可判断一个 run 是完成、不完整、运行中还是存在问题。
2. 用户可以对两个或多个 runs 比较关键指标、完成度、失败结构和缓存复用情况。
3. 用户可以从 run 级失败摘要下钻到具体失败样例记录。
4. 用户可以打开单个样例，在页面内预览关键产物，查看相关日志和 metrics，并保存备注、标签和审查状态。
5. 用户可以导出 run 摘要、对比结果和审查记录。
6. 整个服务可以在独立环境中运行，而不依赖主 COAST GPU 运行时。

## 15. 默认假设

- 范围覆盖所有 COAST runs，而不仅是 `paper/mevis_v1_main`。
- 产品策略为 observability-first。
- 交付形态为 FastAPI monolith。
- 首版允许的操作范围为只读查看、审查标注和导出。
- review metadata 存储在独立本地 app data 目录。
- Sample Review 要求内嵌产物预览，而不只是文件路径跳转。
- run 发现机制采用后台索引加缓存读取，列表页读取快照而不是现场扫目录。
- 现有 COAST reporting logic 是状态和失败语义的唯一真相源。
- Web 默认中文显示，英文作为显式切换语言。

## 16. 当前实现进展

截至 `2026-04-30`，Web v1 当前已实现并验证的基线包括：

- `Runs` 页面已改为真实 run 索引，不再依赖假数据。
- 索引由 `WebRunIndexService` 提供，使用 `COAST_OUTPUT_ROOT` 扫描 run 目录，并写入本地 JSON 快照缓存。
- 页面默认中文，顶部支持 `zh / en` 切换，语言选择会保留在当前会话中。
- `Run Detail` 只读详情页已经落地，支持从 `Runs` 列表按 `run_path` 下钻，展示运行概览、事件摘要、阶段边界、失败摘要和失败记录。
- `Failures` 全局页面已落地，支持基于 failure snapshot 的筛选、聚合和样例下钻。
- `Compare` 页面已落地，支持多 run 的指标、完成度、缓存和失败结构对比。
- `Sample Review` 已落地，支持样例元信息、Stage1 摘要、frame/mask preview、日志上下文和 review form。
- `Reviews` 全局审查列表已落地，覆盖所有已索引样例，支持 queue-first 视图、筛选和分页。
- `Reviews` 已支持 lightweight inline triage，可直接修改 `review_status`、`bookmarked` 和 `queued_for_review`。
- `tags` 与 `note` 仍由 `Sample Review` 承载，不在 review inbox 列表内编辑。
- review data 已独立存放在 Web 本地 SQLite 中，不写回 run 目录。
- `Sample Review` 已提供按帧原图和 mask overlay 预览接口。
- Web 首版导出已落地：`Run Detail`、`Compare`、`Reviews`、`Failures` 四处支持 CSV 下载。
- 当前默认索引根目录已对齐主线运行文档：未显式设置 `COAST_OUTPUT_ROOT` 时回退到 `/mnt/csip-500/share/fuyijun/coast-runs`。
- 当前未覆盖的后续方向包括：review list inline actions、JSON 导出、README/本地启动说明收口。
- 相关验证已覆盖 Web 首页、详情页、失败页、对比页、样例审查、审查列表、索引层、review store 和报表校验测试。
