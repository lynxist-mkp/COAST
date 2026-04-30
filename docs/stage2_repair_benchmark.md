# Stage2 修复路径真实 Run 基准

本文记录 COAST `retry-mode missing` 修复路径在真实 `MeViS V1` run 上的准确性和速度结果，作为 [src/coast/cli/__init__.py](/mnt/csip-500/share/fuyijun/COAST/src/coast/cli/__init__.py) 中 `ProcessPoolExecutor` 并行修复的验证说明。

## 测试对象

- 真实 run: `/mnt/csip-500/share/fuyijun/coast-runs/paper_mevis_v1_main/full-mevis-v1-gpu2`
- 真实 run 状态:
  - `stage2_completed = 206`
  - `stage2_failed = 0`
  - `metrics_count = 206`
  - `missing_gt = 0`
- 验证脚本:
  - [scripts/reports/verify_run.py](/mnt/csip-500/share/fuyijun/COAST/scripts/reports/verify_run.py)
  - [scripts/reports/analyze_failures.py](/mnt/csip-500/share/fuyijun/COAST/scripts/reports/analyze_failures.py)

## 准确性

真实 run 验收通过：

- `verify_run.py` 输出 `OK`
- `analyze_failures.py` 输出 `no failures`

这表示当前补算后的 run 产物与 `state.json`、`metrics.jsonl`、`run.log` 一致，且没有残留失败样本。

## 速度

基于真实 run 中已完成的 32 个样本做子集基准，输入仍然来自真实 run 的 `artifacts/stage2`，输出写入临时目录。

- `COAST_STAGE2_REPAIR_WORKERS=1`: `21.09s`
- `COAST_STAGE2_REPAIR_WORKERS=8`: `9.12s`
- 速度提升: `2.31x`

该基准同时确认了两组结果完全一致：

- `same_keys = true`
- `same_values = true`

## 结论

`ProcessPoolExecutor` 并行修复对真实 run 的 `result_only` 补算路径有效，既保持了结果一致性，也显著降低了真实数据上的修复耗时。

后续如果需要更大规模的吞吐，可以再考虑把 `COAST_STAGE2_REPAIR_WORKERS` 做成按机器核数或任务规模自适应。
