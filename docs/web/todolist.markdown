# COAST Web Todo List

最后更新：2026-04-30

## 维护规则

- 这份文件只记录 `COAST Web` 子项目的实现状态与后续任务。
- `本次任务` 只放当前尚未闭环的事项。
- `已完成` 只放已经落地、已验证、可作为基线的事项。
- 每条完成项都附最小证据路径，避免只写“done”。

## 当前状态

- 当前 Web 已经形成可用闭环：
  - `Runs -> Run Detail -> Sample Review`
  - `Failures -> Sample Review`
  - `Reviews -> Sample Review`
  - `Compare`
- 后端当前基线：
  - `WebRunIndexService` 提供 run/failure/sample snapshot
  - review data 独立存放在 Web 本地 SQLite
  - frame 与 mask overlay 通过服务端只读接口提供
- 当前 Web 首版导出已落地：
  - `Run Detail` 导出单 run 摘要 CSV
  - `Compare` 导出多 run 对比矩阵 CSV
  - `Reviews` 导出当前筛选结果 CSV
  - `Failures` 导出当前筛选后的 failure records CSV

## 本次任务

### P1

- [ ] 补导出格式扩展评估
  - 目标：判断是否需要在 CSV 之外增加 `JSON` 导出。
  - 说明：当前 PRD 与实现都固定为 CSV-first。

### P2

- [ ] README / 本地启动说明收口
  - 目标：把 Web 当前页面、导出能力和推荐启动方式同步到项目主文档。
  - 相关文件：
    - `README.md`
    - `docs/setup.md`

- [ ] 继续补真实数据流回归测试
  - 目标：在现有页面和导出覆盖基础上继续扩大边界条件测试。
  - 候选方向：
    - 更复杂的 compare warning 组合
    - 更复杂的 review filter / tag 组合
    - 缺失产物下的 sample preview 边界

## 已完成

### P0

- [x] 接通 `coast web` CLI 子命令
  - 结果：可通过 `uv run coast web` 启动 FastAPI Web。
  - 证据：
    - `src/coast/cli/__init__.py`
    - `tests/test_web_app.py`

- [x] 搭起 `Runs` 首页基础壳并接入真实索引
  - 结果：`Runs` 页已读取真实 run 索引，不再依赖假数据。
  - 证据：
    - `src/coast/web/indexing.py`
    - `src/coast/web/routes.py`
    - `src/coast/web/viewmodels.py`
    - `tests/test_web_app.py`
    - `tests/test_web_index.py`

- [x] 默认中文和中英切换
  - 结果：Web 默认中文显示，支持 `zh/en` 切换。
  - 证据：
    - `src/coast/web/i18n.py`
    - `src/coast/web/templates/base.html`
    - `tests/test_web_app.py`

- [x] 完成 `Run Detail` 只读下钻页
  - 结果：支持按 `run_path` 查看单 run 概览、事件摘要、阶段边界和失败摘要。
  - 证据：
    - `src/coast/web/routes.py`
    - `src/coast/web/templates/runs/detail.html`
    - `tests/test_web_app.py`

- [x] 默认索引根目录与主线文档对齐
  - 结果：未显式设置 `COAST_OUTPUT_ROOT` 时默认索引 `coast-runs`。
  - 证据：
    - `src/coast/web/indexing.py`
    - `tests/test_web_index.py`

- [x] 写出并同步 COAST Web PRD
  - 结果：产品目标、顶层视图、状态模型与当前实现基线已成文。
  - 证据：
    - `docs/web/web_prd.md`

### P1

- [x] 落地 `Failures` 页面
  - 结果：已支持全局失败记录浏览、筛选、聚合和样例下钻。
  - 证据：
    - `src/coast/web/indexing.py`
    - `src/coast/web/routes.py`
    - `src/coast/web/templates/failures/index.html`
    - `tests/test_web_app.py`
    - `tests/test_web_index.py`

- [x] 落地 `Compare` 页面
  - 结果：已支持多 run 指标、完成度、缓存和失败结构对比。
  - 证据：
    - `src/coast/web/routes.py`
    - `src/coast/web/viewmodels.py`
    - `src/coast/web/templates/compare/index.html`
    - `tests/test_web_app.py`

- [x] 落地 `Sample Review` 页面
  - 结果：已支持样例元信息、Stage1 摘要、整段 frame 浏览、mask overlay、日志上下文和 review form。
  - 证据：
    - `src/coast/web/routes.py`
    - `src/coast/web/sample_review.py`
    - `src/coast/web/templates/sample_review/index.html`
    - `tests/test_web_app.py`

- [x] 设计并实现 review data 的独立存储
  - 结果：review data 已落地到 Web 本地 SQLite，不写回 run 目录。
  - 证据：
    - `src/coast/web/review_store.py`
    - `tests/test_web_review_store.py`

- [x] 落地 `Review Inbox / Reviews` 全局列表页
  - 结果：已支持覆盖所有已索引样例的 queue-first 列表、筛选和分页。
  - 证据：
    - `src/coast/web/indexing.py`
    - `src/coast/web/routes.py`
    - `src/coast/web/templates/reviews/index.html`
    - `tests/test_web_app.py`
    - `tests/test_web_index.py`

- [x] 给 `Reviews` 增加 inline quick actions
  - 结果：已支持在 `/reviews` 内快速修改 `review_status`、`bookmarked`、`queued_for_review`，并在提交后重跑当前筛选视图。
  - 证据：
    - `src/coast/web/routes.py`
    - `src/coast/web/templates/reviews/index.html`
    - `src/coast/web/review_store.py`
    - `tests/test_web_app.py`
    - `tests/test_web_review_store.py`

- [x] 落地 Web 首版 CSV 导出
  - 结果：`Run Detail`、`Compare`、`Reviews`、`Failures` 已支持 CSV 下载，统一只读，不导出二进制产物。
  - 证据：
    - `src/coast/web/exporters.py`
    - `src/coast/web/routes.py`
    - `src/coast/web/templates/base.html`
    - `tests/test_web_app.py`

## 注意事项

- Web 必须继续复用现有 COAST reports / validation 逻辑，不能在页面层发明第二套状态或失败语义。
- run artifacts 仍然只读；可写面只限 review data。
- 当前导出固定为 CSV-first；如果后续补 JSON，应当作为新需求明确进入 PRD 和测试。
