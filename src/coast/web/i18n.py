from __future__ import annotations

from copy import deepcopy
from typing import Any

DEFAULT_LOCALE = "zh"
SUPPORTED_LOCALES = {"zh", "en"}

_EN_UI: dict[str, Any] = {
    "html_lang": "en",
    "site_name": "COAST Web",
    "page_title": "Runs",
    "brand": "COAST",
    "language": {
        "aria": "Language switch",
        "active": "Current language",
        "zh": "中文",
        "en": "English",
    },
    "nav": {
        "aria": "Primary navigation",
        "runs": "Runs",
        "run_detail": "Run Detail",
        "compare": "Compare",
        "failures": "Failures",
        "reviews": "Reviews",
        "sample_review": "Sample Review",
    },
    "topbar": {
        "search_label": "Search",
        "search_placeholder": "Search runs, experiments, or run IDs",
        "index_status": "Index status",
        "export_summary": "Export summary",
    },
    "filters": {
        "title": "Filter runs",
        "refine": "Refine",
        "collapse": "Collapse",
        "experiment": "Experiment",
        "stage": "Stage",
        "backend": "Backend",
        "scoring_mode": "Scoring mode",
        "status": "Status",
        "time_range": "Time range",
        "all": "All",
        "stage1": "Stage 1",
        "stage2": "Stage 2",
        "qframe": "QFrame",
        "from_json": "From JSON",
        "last_24h": "Last 24h",
        "last_72h": "Last 72h",
        "last_7d": "Last 7 days",
    },
    "table": {
        "status": "Status",
        "experiment": "experiment",
        "run_id": "run_id",
        "stage": "stage",
        "backend": "backend",
        "scoring_mode": "scoring_mode",
        "j": "J",
        "f": "F",
        "jf": "J&F",
        "completed_selected": "completed/selected",
        "missing_gt": "missing_gt",
        "cache": "cache",
        "updated_at": "updated_at",
    },
    "summary": {
        "selected_run": "Selected run",
        "progress": "Progress",
        "cache": "Cache",
        "failure_count": "Failure count",
        "failure_events_one": "failure event",
        "failure_events_many": "failure events",
        "issues_one": "issue",
        "issues_many": "issues",
        "metrics": "Metrics",
        "run_status": "Run status",
        "metrics_count": "metrics_count",
        "health_summary": "Health summary",
        "validation_issues": "Validation issues",
        "no_validation_issues": "No validation issues recorded.",
        "no_selected_run": "No selected run.",
    },
    "states": {
        "empty_title": "No indexed runs yet.",
        "empty_body": "Configure the indexer and point COAST Web at a run output root. This shell is ready to host real RunSummary data once the service layer is wired in.",
        "empty_action": "Configure the indexer",
        "no_results_title": "No runs match the current filters.",
        "no_results_body": "The current filter combination excludes the available summaries. Clear filters or broaden the status and experiment scope to resume comparison.",
        "no_results_action": "Clear filters",
    },
    "snapshot": {
        "no_index": "No index available yet",
        "indexed_runs_one": "Indexed {count} run · refreshed {generated_at}",
        "indexed_runs_many": "Indexed {count} runs · refreshed {generated_at}",
    },
    "status_labels": {
        "running": "Running",
        "complete": "Complete",
        "incomplete": "Incomplete",
        "issue": "Issue",
    },
    "events": {
        "run_start": "Run start",
        "stage_start": "Stage start",
        "stage_end": "Stage end",
        "sample_completed": "Sample completed",
        "sample_failed": "Sample failed",
        "sample_skipped": "Sample skipped",
        "sample_repair_failed": "Repair failed",
        "cache_hit": "Cache hit",
        "cache_miss": "Cache miss",
    },
    "failure_kinds": {
        "sample_failed": "Sample failed",
        "sample_skipped": "Sample skipped",
        "sample_repair_failed": "Repair failed",
        "other": "Other",
    },
    "detail": {
        "page_title": "Run Detail",
        "back_to_runs": "Back to runs",
        "overview": "Overview",
        "event_summary": "Event summary",
        "stage_boundaries": "Stage boundaries",
        "failure_summary": "Failure summary",
        "failure_records": "Failure records",
        "failure_entry": "Jump to failure summary",
        "run_path": "Run path",
        "run_dir": "Run directory",
        "method": "Method",
        "event": "Event",
        "count": "Count",
        "sample_count": "Sample count",
        "completed": "Completed",
        "failed": "Failed",
        "missing_gt": "Missing GT",
        "reason": "Reason",
        "error_type": "Error type",
        "error_message": "Error message",
        "not_found": "Run not found.",
        "no_events": "No event summary available.",
        "no_failures": "No failure records available.",
    },
    "failures_page": {
        "page_title": "Failures",
        "title": "Failures",
        "description": "Browse failure, skip, and repair issues across indexed COAST runs.",
        "filters_title": "Filter failures",
        "summary_title": "Failure summary",
        "records_title": "Failure records",
        "run": "Run",
        "run_path": "Run path",
        "sample_key": "Sample key",
        "failure_kind": "Failure kind",
        "reason": "Reason",
        "error_type": "Error type",
        "error_message": "Error message",
        "source": "Source",
        "action": "Action",
        "view_run_detail": "View run detail",
        "open_sample_review": "Open sample review",
        "empty_title": "No failure records available.",
        "empty_body": "The indexed runs do not currently contain failures, skips, or repair errors.",
        "no_results_title": "No failure records match the current filters.",
        "no_results_body": "Try clearing one or more filters to inspect the available failure records.",
        "clear_filters": "Clear filters",
    },
    "compare_page": {
        "page_title": "Compare",
        "title": "Compare",
        "description": "Select 2 or more runs to compare key metrics, completion, cache, and failure structure.",
        "select_runs": "Select runs",
        "field": "Field",
        "selection_required_title": "Compare",
        "selection_required_body": "Select at least 2 runs to render a comparison.",
        "empty_title": "No indexed runs available.",
        "empty_body": "Point COAST Web at a run output root before using Compare.",
        "warnings_title": "Comparison warnings",
        "incomparable_warning": "These runs differ in stage, backend, or scoring mode and are only suitable for reference comparison.",
    },
    "sample_review_page": {
        "page_title": "Sample Review",
        "title": "Sample Review",
        "description": "Review sample-level artifacts, frame previews, and notes for indexed COAST runs.",
        "selection_required_title": "Sample Review",
        "selection_required_body": "Select a run and sample to start reviewing.",
        "run": "Run",
        "sample": "Sample",
        "frame": "Frame",
        "metadata_title": "Sample metadata",
        "preview_title": "Artifacts and preview",
        "logs_title": "Log context",
        "review_title": "Review form",
        "dataset": "Dataset",
        "video": "Video",
        "exp_id": "exp_id",
        "sentence": "Sentence",
        "sample_key": "Sample key",
        "previous_sample": "Previous sample",
        "next_sample": "Next sample",
        "previous_frame": "Previous frame",
        "next_frame": "Next frame",
        "raw_frame": "Raw frame",
        "mask_overlay": "Mask overlay",
        "stage1_clauses": "Clauses",
        "stage1_frame_indices": "frame_indices",
        "stage1_selected_clip_indices": "selected_clip_indices",
        "stage1_candidate_windows": "Candidate windows",
        "metrics_title": "Metrics",
        "review_status": "Review status",
        "tags": "Tags",
        "note": "Note",
        "bookmarked": "Bookmarked",
        "queued_for_review": "Queued for review",
        "updated_at": "Updated at",
        "save": "Save review",
        "open_run_detail": "Open run detail",
        "warning_frame_dir_missing": "Frame directory is missing or unreadable.",
        "warning_stage1_missing": "Stage1 artifact is missing.",
        "warning_mask_missing": "Stage2 mask artifact is missing.",
        "no_logs": "No sample-specific log entries available.",
        "no_failures": "No failure records for this sample.",
    },
    "reviews_page": {
        "page_title": "Reviews",
        "title": "Reviews",
        "description": "Browse all indexed samples, filter review state, and jump into the sample review workspace.",
        "default_review_status": "待审查",
        "default_queue_notice": "Current default view: review queue.",
        "fallback_all_notice": "No queued samples were found, so this view falls back to all indexed samples.",
        "filters_title": "Filter samples",
        "summary_title": "Review summary",
        "records_title": "Sample records",
        "run": "Run",
        "sample_key": "Sample key",
        "dataset": "Dataset",
        "video": "Video",
        "exp_id": "exp_id",
        "sentence": "Sentence",
        "review_status": "Review status",
        "bookmarked": "Bookmarked",
        "queued_for_review": "Queued for review",
        "tags": "Tags",
        "updated_at": "Updated at",
        "has_failure": "Has failure",
        "has_metrics": "Has metrics",
        "action": "Action",
        "save": "Save",
        "open_sample_review": "Open sample review",
        "results_count": "Results",
        "queued_count": "Queued",
        "bookmarked_count": "Bookmarked",
        "distribution_title": "Review status distribution",
        "yes": "Yes",
        "no": "No",
        "tag": "Tag",
        "search": "Search",
        "pagination": "Page {page} / total {count} samples",
        "prev_page": "Previous page",
        "next_page": "Next page",
        "empty_title": "No reviewable samples available.",
        "empty_body": "The indexed runs do not currently expose any sample records.",
        "no_results_title": "No samples match the current filters.",
        "no_results_body": "Try clearing one or more filters to inspect the available sample records.",
    },
}

_ZH_UI: dict[str, Any] = {
    "html_lang": "zh-CN",
    "site_name": "COAST Web",
    "page_title": "运行",
    "brand": "COAST",
    "language": {
        "aria": "语言切换",
        "active": "当前语言",
        "zh": "中文",
        "en": "English",
    },
    "nav": {
        "aria": "主导航",
        "runs": "运行",
        "run_detail": "运行详情",
        "compare": "对比",
        "failures": "失败",
        "reviews": "审查列表",
        "sample_review": "样例审查",
    },
    "topbar": {
        "search_label": "搜索",
        "search_placeholder": "搜索运行、实验或运行 ID",
        "index_status": "索引状态",
        "export_summary": "导出摘要",
    },
    "filters": {
        "title": "筛选运行",
        "refine": "展开",
        "collapse": "收起",
        "experiment": "实验",
        "stage": "阶段",
        "backend": "后端",
        "scoring_mode": "评分模式",
        "status": "状态",
        "time_range": "时间范围",
        "all": "全部",
        "stage1": "阶段 1",
        "stage2": "阶段 2",
        "qframe": "QFrame",
        "from_json": "JSON",
        "last_24h": "最近 24 小时",
        "last_72h": "最近 72 小时",
        "last_7d": "最近 7 天",
    },
    "table": {
        "status": "状态",
        "experiment": "实验",
        "run_id": "运行 ID",
        "stage": "阶段",
        "backend": "后端",
        "scoring_mode": "评分模式",
        "j": "J",
        "f": "F",
        "jf": "J&F",
        "completed_selected": "已完成/已选择",
        "missing_gt": "缺失 GT",
        "cache": "缓存",
        "updated_at": "更新时间",
    },
    "summary": {
        "selected_run": "已选择运行",
        "progress": "进度",
        "cache": "缓存",
        "failure_count": "失败次数",
        "failure_events_one": "条失败事件",
        "failure_events_many": "条失败事件",
        "issues_one": "个问题",
        "issues_many": "个问题",
        "metrics": "指标",
        "run_status": "运行状态",
        "metrics_count": "指标数",
        "health_summary": "健康摘要",
        "validation_issues": "验证问题",
        "no_validation_issues": "无验证问题记录。",
        "no_selected_run": "暂无已选择运行。",
    },
    "states": {
        "empty_title": "暂无已索引运行。",
        "empty_body": "请配置索引器，并将 COAST Web 指向运行输出根目录。待服务层接通后，这里会展示真实的运行摘要数据。",
        "empty_action": "配置索引器",
        "no_results_title": "没有运行符合当前筛选条件。",
        "no_results_body": "当前筛选组合排除了所有可用摘要。清除筛选或放宽状态和实验范围后再查看。",
        "no_results_action": "清除筛选",
    },
    "snapshot": {
        "no_index": "暂无可用索引",
        "indexed_runs_one": "已索引 {count} 个运行 · 刷新于 {generated_at}",
        "indexed_runs_many": "已索引 {count} 个运行 · 刷新于 {generated_at}",
    },
    "status_labels": {
        "running": "运行中",
        "complete": "已完成",
        "incomplete": "不完整",
        "issue": "异常/有问题",
    },
    "events": {
        "run_start": "运行开始",
        "stage_start": "阶段开始",
        "stage_end": "阶段结束",
        "sample_completed": "样本完成",
        "sample_failed": "样本失败",
        "sample_skipped": "样本跳过",
        "sample_repair_failed": "修复失败",
        "cache_hit": "缓存命中",
        "cache_miss": "缓存未命中",
    },
    "failure_kinds": {
        "sample_failed": "样本失败",
        "sample_skipped": "样本跳过",
        "sample_repair_failed": "修复失败",
        "other": "其他",
    },
    "detail": {
        "page_title": "运行详情",
        "back_to_runs": "返回运行列表",
        "overview": "运行概览",
        "event_summary": "事件摘要",
        "stage_boundaries": "阶段边界",
        "failure_summary": "失败摘要",
        "failure_records": "失败记录",
        "failure_entry": "跳转到失败摘要",
        "run_path": "运行路径",
        "run_dir": "运行目录",
        "method": "方法",
        "event": "事件",
        "count": "数量",
        "sample_count": "样本数",
        "completed": "已完成",
        "failed": "失败",
        "missing_gt": "缺失 GT",
        "reason": "原因",
        "error_type": "错误类型",
        "error_message": "错误信息",
        "not_found": "未找到该运行。",
        "no_events": "暂无事件摘要。",
        "no_failures": "暂无失败记录。",
    },
    "failures_page": {
        "page_title": "失败",
        "title": "失败",
        "description": "统一查看已索引 COAST runs 中的失败、跳过和修复异常。",
        "filters_title": "筛选失败记录",
        "summary_title": "失败摘要",
        "records_title": "失败记录",
        "run": "运行",
        "run_path": "运行路径",
        "sample_key": "样本键",
        "failure_kind": "失败类型",
        "reason": "原因",
        "error_type": "错误类型",
        "error_message": "错误信息",
        "source": "来源",
        "action": "操作",
        "view_run_detail": "查看运行详情",
        "open_sample_review": "打开样例审查",
        "empty_title": "暂无失败记录。",
        "empty_body": "当前已索引运行中没有失败、跳过或修复异常。",
        "no_results_title": "没有失败记录符合当前筛选条件。",
        "no_results_body": "请清除部分筛选条件后重试。",
        "clear_filters": "清除筛选",
    },
    "compare_page": {
        "page_title": "对比",
        "title": "对比",
        "description": "选择 2 个或更多运行，对比关键指标、完成度、缓存和失败结构。",
        "select_runs": "选择运行",
        "field": "字段",
        "selection_required_title": "对比",
        "selection_required_body": "至少选择 2 个运行后才会显示正式对比结果。",
        "empty_title": "暂无可用于对比的已索引运行。",
        "empty_body": "请先把 COAST Web 指向运行输出根目录，再使用对比页。",
        "warnings_title": "对比提示",
        "incomparable_warning": "这些运行的 stage、backend 或 scoring mode 不一致，仅供参考比较。",
    },
    "sample_review_page": {
        "page_title": "样例审查",
        "title": "样例审查",
        "description": "查看已索引 COAST runs 的样例级产物、整段视频预览和审查记录。",
        "selection_required_title": "样例审查",
        "selection_required_body": "选择一个运行和样例以开始审查。",
        "run": "运行",
        "sample": "样例",
        "frame": "帧",
        "metadata_title": "样例元信息",
        "preview_title": "产物与预览",
        "logs_title": "日志上下文",
        "review_title": "审查表单",
        "dataset": "数据集",
        "video": "视频",
        "exp_id": "exp_id",
        "sentence": "句子",
        "sample_key": "样本键",
        "previous_sample": "上一个样例",
        "next_sample": "下一个样例",
        "previous_frame": "上一帧",
        "next_frame": "下一帧",
        "raw_frame": "原始帧",
        "mask_overlay": "Mask 叠加",
        "stage1_clauses": "子句",
        "stage1_frame_indices": "frame_indices",
        "stage1_selected_clip_indices": "selected_clip_indices",
        "stage1_candidate_windows": "候选窗口",
        "metrics_title": "指标摘要",
        "review_status": "审查状态",
        "tags": "标签",
        "note": "备注",
        "bookmarked": "已加书签",
        "queued_for_review": "加入复查队列",
        "updated_at": "更新时间",
        "save": "保存审查",
        "open_run_detail": "打开运行详情",
        "warning_frame_dir_missing": "帧目录缺失或不可读。",
        "warning_stage1_missing": "Stage1 产物缺失。",
        "warning_mask_missing": "Stage2 mask 产物缺失。",
        "no_logs": "暂无该样例相关日志。",
        "no_failures": "该样例暂无失败记录。",
    },
    "reviews_page": {
        "page_title": "审查列表",
        "title": "审查列表",
        "description": "统一查看所有已索引样例的审查状态，并跳转到单样例工作台继续处理。",
        "default_review_status": "待审查",
        "default_queue_notice": "当前默认视图：复查队列。",
        "fallback_all_notice": "当前没有复查队列，已回退为全部样例视图。",
        "filters_title": "筛选样例",
        "summary_title": "审查摘要",
        "records_title": "样例记录",
        "run": "运行",
        "sample_key": "样本键",
        "dataset": "数据集",
        "video": "视频",
        "exp_id": "exp_id",
        "sentence": "句子",
        "review_status": "审查状态",
        "bookmarked": "已加书签",
        "queued_for_review": "加入复查队列",
        "tags": "标签",
        "updated_at": "更新时间",
        "has_failure": "含失败",
        "has_metrics": "含指标",
        "action": "操作",
        "save": "保存",
        "open_sample_review": "打开样例审查",
        "results_count": "结果数",
        "queued_count": "复查队列",
        "bookmarked_count": "书签数",
        "distribution_title": "审查状态分布",
        "yes": "是",
        "no": "否",
        "tag": "标签",
        "search": "搜索",
        "pagination": "第 {page} 页 / 共 {count} 个样例",
        "prev_page": "上一页",
        "next_page": "下一页",
        "empty_title": "暂无可审查样例。",
        "empty_body": "当前已索引运行还没有可用于审查的样例记录。",
        "no_results_title": "没有样例符合当前筛选条件。",
        "no_results_body": "请清除部分筛选条件后重试。",
    },
}

_ISSUE_TRANSLATIONS: dict[str, str] = {
    "summary.json: missing or invalid": "summary.json：缺失或无效",
    "state.json: missing or invalid": "state.json：缺失或无效",
    "metrics.jsonl: missing or empty": "metrics.jsonl：缺失或为空",
    "logs/run.log: missing or empty": "logs/run.log：缺失或为空",
    "metrics.jsonl sample keys do not match state.metrics keys": "metrics.jsonl 样本键与 state.metrics 键不一致",
    "run is incomplete or missing final stage_end event": "运行未完成或缺少最终 stage_end 事件",
    "summary.count=": "summary.count=",
    "summary.execution_count=": "summary.execution_count=",
    "state.completed=": "state.completed=",
    "summary.metrics_count=": "summary.metrics_count=",
    "summary.J does not match computed metric summary": "summary.J 与计算出的指标汇总不一致",
    "summary.F does not match computed metric summary": "summary.F 与计算出的指标汇总不一致",
    "summary.J&F does not match computed metric summary": "summary.J&F 与计算出的指标汇总不一致",
    "summary.stage2_completed + stage2_failed does not match execution_count": "summary.stage2_completed + stage2_failed 与 execution_count 不一致",
    "stage2_completed + stage2_failed does not match state.selected": "stage2_completed + stage2_failed 与 state.selected 不一致",
    "stage2_completed - missing_gt does not match metrics_count": "stage2_completed - missing_gt 与 metrics_count 不一致",
    "summary.cache_hits does not match cached field totals": "summary.cache_hits 与缓存字段总数不一致",
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def normalize_locale(value: str | None) -> str:
    locale = (value or "").strip().lower()
    if locale.startswith("en"):
        return "en"
    if locale.startswith("zh"):
        return "zh"
    return DEFAULT_LOCALE


def get_ui_text(locale: str | None) -> dict[str, Any]:
    normalized = normalize_locale(locale)
    if normalized == "en":
        return deepcopy(_EN_UI)
    return _deep_merge(_EN_UI, _ZH_UI)


def format_snapshot_label(*, locale: str, count: int, generated_at: str) -> str:
    ui = get_ui_text(locale)
    key = "indexed_runs_one" if count == 1 else "indexed_runs_many"
    return ui["snapshot"][key].format(count=count, generated_at=generated_at)


def translate_cache_summary(*, locale: str, hits: int, misses: int) -> str:
    ui = get_ui_text(locale)
    if normalize_locale(locale) == "en":
        return f"{hits} hit / {misses} miss"
    return f"{hits} 次命中 / {misses} 次未命中"


def translate_issue_message(message: str, locale: str) -> str:
    if normalize_locale(locale) == "en":
        return message
    for prefix, translated in _ISSUE_TRANSLATIONS.items():
        if message == prefix:
            return translated
        if prefix.endswith("=") and message.startswith(prefix):
            return translated + message[len(prefix) :]
    return message


def translate_event_label(event: str, locale: str) -> str:
    ui = get_ui_text(locale)
    return ui.get("events", {}).get(event, event)


def translate_failure_kind(kind: str, locale: str) -> str:
    ui = get_ui_text(locale)
    return ui.get("failure_kinds", {}).get(kind, kind)


def translate_stage_label(stage: str, locale: str) -> str:
    normalized = normalize_locale(locale)
    ui = get_ui_text(normalized)
    if stage == "stage1":
        return ui["filters"]["stage1"]
    if stage == "stage2":
        return ui["filters"]["stage2"]
    if not stage or stage == "unknown":
        return "unknown" if normalized == "en" else "未知"
    return stage if normalized == "en" else stage


def format_health_summary(
    *,
    locale: str,
    status_key: str,
    issues_count: int,
    selected_count: int,
    completed_count: int,
    metrics_count: int,
    failure_count: int,
    cache_summary: str,
) -> str:
    if normalize_locale(locale) == "en":
        if status_key == "complete":
            if issues_count:
                return f"Validation completed with {issues_count} issue(s) and {failure_count} failure event(s)."
            return f"Validation completed cleanly with {metrics_count} metrics and {cache_summary}."
        if status_key == "running":
            return f"Run is still executing: {completed_count}/{selected_count} samples finished and {failure_count} failure event(s) observed."
        if status_key == "incomplete":
            return "Artifacts are partially readable, but the run has not reached a trustworthy complete state."
        return f"Validation surfaced {issues_count} issue(s) across {failure_count} failure event(s)."

    if status_key == "complete":
        if issues_count:
            return f"校验完成，但存在 {issues_count} 个问题和 {failure_count} 条失败事件。"
        return f"校验完成，包含 {metrics_count} 个指标，缓存情况为 {cache_summary}。"
    if status_key == "running":
        return f"运行仍在执行：{completed_count}/{selected_count} 个样本已完成，已观察到 {failure_count} 条失败事件。"
    if status_key == "incomplete":
        return "产物当前可部分读取，但运行尚未达到可信完成状态。"
    return f"校验发现 {issues_count} 个问题，共 {failure_count} 条失败事件。"


__all__ = [
    "DEFAULT_LOCALE",
    "SUPPORTED_LOCALES",
    "format_health_summary",
    "format_snapshot_label",
    "get_ui_text",
    "normalize_locale",
    "translate_event_label",
    "translate_failure_kind",
    "translate_cache_summary",
    "translate_issue_message",
    "translate_stage_label",
]
