# COAST Web Todo List

最后更新：2026-04-30

## 维护规则

- 这份文件只记录 `COAST Web` 子项目的实现进度，不记录主实验管线任务。
- `本次任务` 只放当前仍在推进、仍未闭环或仍需补证据的条目。
- `已完成` 只放已经落地并可作为稳定基线的条目。
- 优先级只看 `P0 / P1 / P2`，状态只看 `- [ ]` 和 `- [x]`。
- 不把 PRD 全文复制到这里；这里只保留可执行事项、现状和结论。
- 如果某条任务依赖代码、测试或文档证据，必须附上对应路径。
- 新完成的条目先写结果，再补证据路径，避免只写“done”。

## 当前状态

- 当前 web 子项目已经有可运行的 FastAPI 壳：
  - `coast web` CLI 已接入 `uvicorn`
  - `/` 与 `/runs` 路由可访问
  - 模板、静态样式和基础交互已接通
- 当前 `Runs` 页面已经切到真实索引数据：
  - `src/coast/web/indexing.py`
  - `src/coast/web/viewmodels.py`
  - `src/coast/web/routes.py`
- `Run Detail` 只读详情页已经落地：
  - `src/coast/web/routes.py`
  - `src/coast/web/templates/runs/detail.html`
- 当前默认索引根目录已对齐主线文档：
  - 未显式设置 `COAST_OUTPUT_ROOT` 时回退到 `/mnt/csip-500/share/fuyijun/coast-runs`
- 当前产品目标与范围已经写入 PRD：
  - `docs/web_prd.md`
- 当前自动化已经覆盖 web 壳、真实索引、详情下钻、报表校验和中英切换：
  - `tests/test_web_app.py`
  - `tests/test_web_index.py`
  - `tests/test_reports.py`

## 本次任务

### P0

- [x] 用真实 run 数据替换 `Runs` 页面假数据
  - 结果：`Runs` 页已改为读取真实 run 索引，不再依赖 `fake_data.py`。
  - 证据：
    - `src/coast/web/indexing.py`
    - `src/coast/web/viewmodels.py`
    - `src/coast/web/routes.py`
    - `tests/test_web_app.py`
    - `tests/test_web_index.py`
    - `tests/test_reports.py`

- [x] 给 `Runs` 页补一个可接受的索引层，而不是页面请求时全量扫目录
  - 结果：实现了 `WebRunIndexService`，按 `output_root` 维度生成本地 JSON 快照缓存，页面请求只读取最近一次完成的快照。
  - 证据：
    - `src/coast/web/indexing.py`
    - `src/coast/web/app.py`
    - `src/coast/web/routes.py`
    - `tests/test_web_index.py`
    - `tests/test_web_app.py`

- [x] 给 Web 默认加上中文显示和中英切换
  - 结果：默认语言为中文，顶部支持 `zh / en` 切换，并保留会话偏好。
  - 证据：
    - `src/coast/web/i18n.py`
    - `src/coast/web/templates/base.html`
    - `src/coast/web/static/app.js`
    - `tests/test_web_app.py`

- [x] 落地 `Run Detail` 页面，而不是只保留禁用导航
  - 结果：已支持按 `run_path` 下钻到单 run 详情页，展示指标、完成度、缓存、issue、事件摘要、阶段边界和失败摘要。
  - 证据：
    - `src/coast/web/routes.py`
    - `src/coast/web/viewmodels.py`
    - `src/coast/web/templates/runs/index.html`
    - `src/coast/web/templates/runs/detail.html`
    - `tests/test_web_app.py`

- [x] 让 Web 默认索引根目录对齐主线运行文档
  - 结果：未显式设置 `COAST_OUTPUT_ROOT` 时，Web 默认索引 `/mnt/csip-500/share/fuyijun/coast-runs`，并继续允许环境变量覆盖。
  - 证据：
    - `src/coast/web/indexing.py`
    - `tests/test_web_index.py`

### P1

- [ ] 落地 `Failures` 页面
  - 目标：把失败聚合、失败类型、失败样例下钻做成可浏览界面。
  - 真相源应直接继承：
    - `analyze_failures`
    - `FailureRecord`
  - 相关文件：
    - `src/coast/reports/failures.py`
    - `docs/web_prd.md`

- [ ] 落地 `Compare` 页面
  - 目标：支持多 run 指标、完成度、缓存和失败结构对比。
  - 约束：不引入重跑能力，只读。
  - 相关文档：
    - `docs/web_prd.md`

- [ ] 落地 `Sample Review` 页面
  - 目标：从 run 或 failure 下钻到样例级工作台，查看产物并写 review 元数据。
  - 约束：
    - run artifacts 只读
    - review data 独立存放，不写回 run 目录
  - 相关文档：
    - `docs/web_prd.md`

- [ ] 设计并实现 review data 的独立存储
  - 目标：支持 `review_status / tags / note / bookmarked / updated_at`
  - 约束：首版可不先上数据库，但结构不能阻碍后续迁移。
  - 相关文档：
    - `docs/web_prd.md`

### P2

- [ ] 补 web 真实数据流测试
  - 目标：测试继续向 `Run Detail`、`Compare`、`Failures` 和 `Sample Review` 扩展。
  - 当前已有覆盖：
    - `tests/test_web_app.py`
    - `tests/test_web_index.py`
    - `tests/test_reports.py`
  - 缺口：
    - 路由下钻测试
    - 失败页和对比页测试
    - 样例审查页和 review data 测试

- [ ] 补一个稳定的本地启动说明或脚本
  - 目标：避免再次出现“浏览器一直加载，但端口实际上没在监听”。
  - 当前事实：
    - `coast web --host 127.0.0.1 --port 61946` 可拉起服务
    - 默认 CLI 端口仍是 `8123`
  - 相关文件：
    - `src/coast/cli/__init__.py`
    - `README.md`

## 已完成

### P0

- [x] 接通 `coast web` CLI 子命令
  - 结果：可通过 `uv run coast web` 启动 FastAPI Web。
  - 证据：
    - `src/coast/cli/__init__.py`
    - `tests/test_web_app.py`

- [x] 搭起 `Runs` 首页基础壳
  - 结果：首页、过滤区、状态区、选中 run 摘要面板、基础导航均已可渲染。
  - 证据：
    - `src/coast/web/routes.py`
    - `src/coast/web/templates/base.html`
    - `src/coast/web/templates/runs/index.html`
    - `src/coast/web/templates/partials/filter_controls.html`
    - `src/coast/web/templates/partials/state_panel.html`

- [x] 接通基础静态资源与前端交互
  - 结果：样式和“选中 run”面板联动已经可用。
  - 证据：
    - `src/coast/web/static/theme.css`
    - `src/coast/web/static/app.js`

- [x] 完成 `Runs` 页面真实索引接入
  - 结果：`Runs` 页从假数据切换为真实 run 索引，且保留筛选、空态、无结果态。
  - 证据：
    - `src/coast/web/indexing.py`
    - `src/coast/web/routes.py`
    - `src/coast/web/viewmodels.py`
    - `tests/test_web_app.py`
    - `tests/test_web_index.py`

- [x] 默认中文和中英切换
  - 结果：Web 默认中文显示，支持 `zh/en` 切换，并在页面和前端交互中保留语言状态。
  - 证据：
    - `src/coast/web/i18n.py`
    - `src/coast/web/templates/base.html`
    - `src/coast/web/templates/runs/index.html`
    - `src/coast/web/templates/partials/filter_controls.html`
    - `src/coast/web/templates/partials/state_panel.html`
    - `src/coast/web/static/app.js`
    - `tests/test_web_app.py`

- [x] 完成 `Run Detail` 只读下钻页
  - 结果：支持从 `Runs` 列表进入详情页，按 `run_path` 展示 run 概览、事件摘要、阶段边界和失败摘要。
  - 证据：
    - `src/coast/web/routes.py`
    - `src/coast/web/viewmodels.py`
    - `src/coast/web/templates/runs/detail.html`
    - `tests/test_web_app.py`

- [x] 默认索引根目录与主线文档对齐
  - 结果：Web 在未配置 `COAST_OUTPUT_ROOT` 时默认索引主线输出目录 `coast-runs`。
  - 证据：
    - `src/coast/web/indexing.py`
    - `tests/test_web_index.py`

- [x] 写出 COAST Web v1 PRD
  - 结果：产品目标、范围、五个顶层视图、状态模型和性能约束已成文。
  - 证据：
    - `docs/web_prd.md`

## 阻塞与注意事项

- 当前最大的结构性缺口已经转移到 `Compare`、`Failures` 和 `Sample Review`。
- `Runs` 页现在是可用基线，但不代表产品闭环已经完成。
- 后续页面必须复用现有 COAST report / validation 逻辑，不能在 web 层重新发明一套 run 状态语义。
- `Sample Review` 相关实现必须坚持：
  - run 产物只读
  - review 数据单独存放

## 下一次进入这个项目时先做什么

1. 先读 `docs/web_prd.md`，确认范围没有漂移。
2. 再看 `src/coast/web/routes.py`、`src/coast/web/viewmodels.py` 和 `src/coast/reports/failures.py`，因为下一步主要是对比页和失败页的数据链路。
3. 优先补 `Failures` 或 `Compare` 的真实路由与模板，再继续做 `Sample Review`。
