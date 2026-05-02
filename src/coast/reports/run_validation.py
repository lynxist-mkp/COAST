from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

from coast.tracking import RunState

EXPECTED_CACHE_PHASE_ORDER = [
    "qframe_scores",
    "stage1_plans",
    "clip_masks",
    "full_masks",
    "metrics",
]


@dataclass
class RunBundle:
    run_dir: Path
    summary: dict[str, Any] | None = None
    state: RunState | None = None
    metrics_lines: list[dict[str, Any]] = field(default_factory=list)
    log_entries: list[dict[str, Any]] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)


def _read_json_file(path: Path) -> tuple[Any | None, str | None]:
    try:
        return json.loads(path.read_text()), None
    except FileNotFoundError:
        return None, f"{path.name}: missing"
    except Exception as exc:
        return None, f"{path.name}: {type(exc).__name__}: {exc}"


def _read_jsonl_file(path: Path) -> tuple[list[dict[str, Any]] | None, str | None]:
    try:
        entries: list[dict[str, Any]] = []
        for line_number, raw_line in enumerate(path.read_text().splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"line {line_number} is not a JSON object")
            entries.append(payload)
        return entries, None
    except FileNotFoundError:
        return None, f"{path.name}: missing"
    except Exception as exc:
        return None, f"{path.name}: {type(exc).__name__}: {exc}"


def _state_from_payload(path: Path, payload: Any) -> RunState:
    if not isinstance(payload, dict):
        raise ValueError("state.json must contain a JSON object")
    return RunState(
        path=path,
        selected=list(payload.get("selected") or []),
        completed=list(payload.get("completed") or []),
        metrics=dict(payload.get("metrics") or {}),
        skips=dict(payload.get("skips") or {}),
    )


def load_run_bundle(
    run_dir: Path,
    *,
    require_summary: bool = False,
    require_state: bool = False,
    require_metrics: bool = False,
    require_log: bool = False,
) -> RunBundle:
    summary_path = run_dir / "summary.json"
    state_path = run_dir / "state.json"
    metrics_path = run_dir / "metrics.jsonl"
    run_log_path = run_dir / "logs" / "run.log"
    bundle = RunBundle(run_dir=run_dir)

    summary, issue = _read_json_file(summary_path)
    if issue:
        if require_summary or summary_path.exists():
            bundle.issues.append(issue)
    else:
        bundle.summary = summary if isinstance(summary, dict) else None
        if bundle.summary is None:
            bundle.issues.append(f"{summary_path.name}: expected a JSON object")

    state_payload, issue = _read_json_file(state_path)
    if issue:
        if require_state or state_path.exists():
            bundle.issues.append(issue)
    else:
        try:
            bundle.state = _state_from_payload(state_path, state_payload)
        except Exception as exc:
            bundle.issues.append(f"{state_path.name}: {type(exc).__name__}: {exc}")

    metrics_lines, issue = _read_jsonl_file(metrics_path)
    if issue:
        if require_metrics or metrics_path.exists():
            bundle.issues.append(issue)
    else:
        bundle.metrics_lines = metrics_lines or []

    log_entries, issue = _read_jsonl_file(run_log_path)
    if issue:
        if require_log or run_log_path.exists():
            bundle.issues.append(issue)
    else:
        bundle.log_entries = log_entries or []

    return bundle


def summarize_run_log(entries: list[dict[str, Any]]) -> dict[str, Any]:
    event_counts: Counter[str] = Counter()
    cache_counts: Counter[str] = Counter()
    cache_stage_counts: Counter[str] = Counter()
    cache_stage_kind_counts: Counter[str] = Counter()
    sample_failed_by_error: Counter[str] = Counter()
    sample_failed_by_stage: Counter[str] = Counter()
    sample_skipped_by_reason: Counter[str] = Counter()
    sample_repaired_by_stage: Counter[str] = Counter()
    stage_start: list[dict[str, Any]] = []
    stage_end: list[dict[str, Any]] = []
    retry_selection: dict[str, Any] | None = None
    run_start: dict[str, Any] | None = None

    for entry in entries:
        event = str(entry.get("event") or "unknown")
        event_counts[event] += 1
        if event == "run_start":
            run_start = dict(entry)
        elif event == "retry_selection":
            retry_selection = dict(entry)
        elif event == "stage_start":
            stage_start.append(dict(entry))
        elif event == "stage_end":
            stage_end.append(dict(entry))
        elif event in {"cache_hit", "cache_miss"}:
            stage = str(entry.get("stage") or "unknown")
            kind = str(entry.get("kind") or "unknown")
            cache_counts[event] += 1
            cache_stage_counts[f"{event}:{stage}"] += 1
            cache_stage_kind_counts[f"{event}:{stage}:{kind}"] += 1
        elif event == "sample_failed":
            sample_failed_by_stage[str(entry.get("stage") or "unknown")] += 1
            sample_failed_by_error[str(entry.get("error_type") or "unknown")] += 1
        elif event == "sample_repaired":
            sample_repaired_by_stage[str(entry.get("stage") or "unknown")] += 1
        elif event == "sample_skipped":
            sample_skipped_by_reason[str(entry.get("reason") or "unknown")] += 1

    return {
        "event_counts": dict(event_counts),
        "cache_counts": dict(cache_counts),
        "cache_stage_counts": dict(cache_stage_counts),
        "cache_stage_kind_counts": dict(cache_stage_kind_counts),
        "sample_failed_by_error": dict(sample_failed_by_error),
        "sample_failed_by_stage": dict(sample_failed_by_stage),
        "sample_repaired_by_stage": dict(sample_repaired_by_stage),
        "sample_skipped_by_reason": dict(sample_skipped_by_reason),
        "stage_start": stage_start,
        "stage_end": stage_end,
        "retry_selection": retry_selection,
        "run_start": run_start,
    }


def summarize_state_metrics(state: RunState | None) -> dict[str, float | int]:
    if state is None:
        return {"count": 0}
    if not state.metrics:
        return {"count": 0}
    return {
        "count": len(state.metrics),
        "J": mean(item.get("J", 0.0) for item in state.metrics.values()),
        "F": mean(item.get("F", 0.0) for item in state.metrics.values()),
        "J&F": mean(item.get("J&F", 0.0) for item in state.metrics.values()),
    }


def _compare_float(expected: float, actual: float, *, tolerance: float = 1e-9) -> bool:
    return math.isclose(expected, actual, rel_tol=tolerance, abs_tol=tolerance)


def _metric_lines_by_key(metrics_lines: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    metric_map: dict[str, dict[str, float]] = {}
    for line in metrics_lines:
        key = str(line.get("sample_key") or "")
        if not key:
            continue
        metric_map[key] = {
            "J": float(line.get("J", 0.0)),
            "F": float(line.get("F", 0.0)),
            "J&F": float(line.get("J&F", 0.0)),
        }
    return metric_map


def _read_metric_line_issue(line: dict[str, Any]) -> str | None:
    required_fields = ("sample_key", "J", "F", "J&F")
    missing = [field for field in required_fields if field not in line]
    if missing:
        return f"metrics.jsonl: missing fields {', '.join(missing)}"
    return None


def validate_run_bundle(bundle: RunBundle, *, require_complete: bool = True) -> dict[str, Any]:
    issues = list(bundle.issues)
    summary = bundle.summary or {}
    retry_mode = str(summary.get("retry_mode") or "none")
    state = bundle.state
    metrics_summary = summarize_state_metrics(state)
    metric_lines = _metric_lines_by_key(bundle.metrics_lines)
    log_entries = bundle.log_entries
    if log_entries and retry_mode != "none":
        last_run_start = None
        for index, entry in enumerate(log_entries):
            if str(entry.get("event") or "") == "run_start":
                last_run_start = index
        if last_run_start is not None:
            log_entries = log_entries[last_run_start:]
    log_summary = summarize_run_log(log_entries)

    if bundle.summary is None:
        issues.append("summary.json: missing or invalid")
    if state is None:
        issues.append("state.json: missing or invalid")
    if not bundle.metrics_lines:
        issues.append("metrics.jsonl: missing or empty")
    if not bundle.log_entries:
        issues.append("logs/run.log: missing or empty")

    for line in bundle.metrics_lines:
        issue = _read_metric_line_issue(line)
        if issue:
            issues.append(issue)
    if state is not None and metric_lines:
        metric_keys = set(metric_lines.keys())
        state_keys = set(state.metrics)
        if retry_mode == "none":
            if metric_keys != state_keys:
                issues.append("metrics.jsonl sample keys do not match state.metrics keys")
        elif not state_keys.issubset(metric_keys):
            issues.append("metrics.jsonl is missing some state.metrics keys")
    if state is not None and metric_lines:
        for key, metric in state.metrics.items():
            line_metric = metric_lines.get(key)
            if line_metric is None:
                issues.append(f"metrics.jsonl missing metric line for {key}")
                continue
            for name in ("J", "F", "J&F"):
                if name in metric and not _compare_float(float(metric[name]), float(line_metric[name])):
                    issues.append(f"metrics.jsonl[{key}].{name} does not match state.metrics")

    if summary and state is not None:
        selected_count = len(state.selected)
        completed_count = len(state.completed)
        metrics_count = len(state.metrics)
        skips_count = len(state.skips)

        if summary.get("count") != selected_count:
            issues.append(f"summary.count={summary.get('count')!r} != state.selected={selected_count!r}")
        if retry_mode == "none":
            if summary.get("execution_count") != selected_count:
                issues.append(f"summary.execution_count={summary.get('execution_count')!r} != state.selected={selected_count!r}")
            if completed_count != selected_count:
                issues.append(f"state.completed={completed_count!r} != state.selected={selected_count!r}")
        else:
            if summary.get("execution_count") != completed_count:
                issues.append(f"summary.execution_count={summary.get('execution_count')!r} != state.completed={completed_count!r}")
            if summary.get("retry_selected_count") is not None and summary["retry_selected_count"] != completed_count:
                issues.append("summary.retry_selected_count does not match state.completed")
            if summary.get("retry_total_count") is not None and summary["retry_total_count"] != selected_count:
                issues.append("summary.retry_total_count does not match state.selected")
        if summary.get("metrics_count") != metrics_count:
            issues.append(f"summary.metrics_count={summary.get('metrics_count')!r} != state.metrics={metrics_count!r}")
        if summary.get("stage2_completed") is not None and summary.get("stage2_failed") is not None:
            if summary["stage2_completed"] + summary["stage2_failed"] != summary.get("execution_count"):
                issues.append("stage2_completed + stage2_failed does not match execution_count")
        if summary.get("stage2_completed") is not None and summary.get("missing_gt") is not None:
            if summary["stage2_completed"] - summary["missing_gt"] != summary.get("metrics_count"):
                issues.append("stage2_completed - missing_gt does not match metrics_count")
        if summary.get("J") is not None and not _compare_float(float(summary["J"]), float(metrics_summary.get("J", 0.0))):
            issues.append("summary.J does not match computed metric summary")
        if summary.get("F") is not None and not _compare_float(float(summary["F"]), float(metrics_summary.get("F", 0.0))):
            issues.append("summary.F does not match computed metric summary")
        if summary.get("J&F") is not None and not _compare_float(float(summary["J&F"]), float(metrics_summary.get("J&F", 0.0))):
            issues.append("summary.J&F does not match computed metric summary")

        if summary.get("stage") and summary["stage"] != "stage2":
            issues.append(f"summary.stage={summary['stage']!r} != 'stage2'")

        if summary.get("cache_execution") is not None and summary.get("cache_execution") != "batch_phases":
            issues.append(f"summary.cache_execution={summary.get('cache_execution')!r} != 'batch_phases'")
        if summary.get("cache_phase_order") is not None and list(summary["cache_phase_order"]) != EXPECTED_CACHE_PHASE_ORDER:
            issues.append("summary.cache_phase_order does not match expected batch phase order")

        if summary.get("stage2_completed") is not None:
            sample_completed = log_summary["event_counts"].get("sample_completed", 0) + log_summary["event_counts"].get("sample_repaired", 0)
            sample_skipped = log_summary["sample_skipped_by_reason"].get("missing_gt", 0)
            if summary["stage2_completed"] != sample_completed + sample_skipped:
                issues.append("stage2_completed does not match sample_completed + missing_gt log events")
        if summary.get("stage2_failed") is not None and log_summary["event_counts"].get("sample_failed", 0) != summary["stage2_failed"]:
            issues.append("summary.stage2_failed does not match sample_failed log events")
        if summary.get("missing_gt") is not None and log_summary["sample_skipped_by_reason"].get("missing_gt", 0) != summary["missing_gt"]:
            issues.append("summary.missing_gt does not match sample_skipped(missing_gt) log events")
        if summary.get("metrics_count") is not None and (
            log_summary["event_counts"].get("sample_completed", 0) + log_summary["event_counts"].get("sample_repaired", 0)
        ) != summary["metrics_count"]:
            issues.append("summary.metrics_count does not match sample_completed + sample_repaired log events")

        if retry_mode == "none" and summary.get("stage2_completed") is not None and summary.get("stage2_failed") is not None:
            if summary["stage2_completed"] + summary["stage2_failed"] != len(state.selected):
                issues.append("stage2_completed + stage2_failed does not match state.selected")

        if summary.get("cache_hits") is not None:
            cache_hit_total = sum(int(summary.get(field, 0) or 0) for field in ("qframe_cached", "stage1_cached", "clip_mask_cached", "full_mask_cached", "metrics_cached"))
            if cache_hit_total != int(summary["cache_hits"]):
                issues.append("summary.cache_hits does not match cached field totals")
        if summary.get("cache_misses") is not None:
            cache_miss_events = log_summary["cache_counts"].get("cache_miss", 0)
            if cache_miss_events > 0 and summary["cache_misses"] < 0:
                issues.append("summary.cache_misses is invalid")

    incomplete = require_complete and (
        not summary
        or summary.get("status") == "initialized"
        or not log_summary["stage_end"]
        or (summary.get("stage") is not None and summary.get("stage") != "stage2")
    )
    if incomplete:
        issues.append("run is incomplete or missing final stage_end event")

    ok = not issues and not incomplete
    return {
        "run_dir": str(bundle.run_dir),
        "ok": ok,
        "status": "complete" if not incomplete else "incomplete",
        "issues": issues,
        "summary": summary or None,
        "state": None
        if state is None
        else {
            "selected_count": len(state.selected),
            "completed_count": len(state.completed),
            "metrics_count": len(state.metrics),
            "skips_count": len(state.skips),
        },
        "metrics": {
            "line_count": len(bundle.metrics_lines),
            "summary": metrics_summary,
        },
        "log": {
            "event_counts": log_summary["event_counts"],
            "cache_counts": log_summary["cache_counts"],
            "cache_stage_counts": log_summary["cache_stage_counts"],
            "cache_stage_kind_counts": log_summary["cache_stage_kind_counts"],
            "sample_failed_by_error": log_summary["sample_failed_by_error"],
            "sample_failed_by_stage": log_summary["sample_failed_by_stage"],
            "sample_repaired_by_stage": log_summary["sample_repaired_by_stage"],
            "sample_skipped_by_reason": log_summary["sample_skipped_by_reason"],
        },
    }


def validate_run_dir(run_dir: Path) -> dict[str, Any]:
    bundle = load_run_bundle(
        Path(run_dir).expanduser(),
        require_summary=True,
        require_state=True,
        require_metrics=True,
        require_log=True,
    )
    return validate_run_bundle(bundle)


def _jsonable_report(report: dict[str, Any]) -> dict[str, Any]:
    log = report.get("log") or {}
    return {
        "run_dir": report.get("run_dir"),
        "ok": report.get("ok"),
        "status": report.get("status"),
        "issues": list(report.get("issues") or []),
        "summary": report.get("summary"),
        "state": report.get("state"),
        "metrics": report.get("metrics"),
        "log": {
            "event_counts": log.get("event_counts") or {},
            "cache_counts": log.get("cache_counts") or {},
            "cache_stage_counts": log.get("cache_stage_counts") or {},
            "cache_stage_kind_counts": log.get("cache_stage_kind_counts") or {},
            "sample_failed_by_error": log.get("sample_failed_by_error") or {},
            "sample_failed_by_stage": log.get("sample_failed_by_stage") or {},
            "sample_skipped_by_reason": log.get("sample_skipped_by_reason") or {},
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="verify_run", description="Verify COAST run artifacts.")
    parser.add_argument("runs", nargs="+", help="Run directories to verify.")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of human-readable text.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    reports = [validate_run_dir(Path(run)) for run in args.runs]
    if args.json:
        print(json.dumps({"runs": [_jsonable_report(report) for report in reports]}, indent=2, ensure_ascii=False))
    else:
        for report in reports:
            print(f"=== {report['run_dir']} ===")
            print("OK" if report["ok"] else "ISSUES")
            print(f"status: {report['status']}")
            summary = report.get("summary") or {}
            state = report.get("state") or {}
            metrics = report.get("metrics") or {}
            log = report.get("log") or {}
            print(
                "summary:",
                " ".join(
                    f"{key}={summary[key]}"
                    for key in ("stage2_completed", "stage2_failed", "metrics_count", "cache_hits", "cache_misses")
                    if key in summary
                ),
            )
            print(
                "state:",
                " ".join(f"{key}={state[key]}" for key in ("selected_count", "completed_count", "metrics_count", "skips_count") if key in state),
            )
            print(
                "metrics:",
                " ".join(f"{key}={metrics['summary'][key]}" for key in ("count", "J", "F", "J&F") if key in metrics.get("summary", {})),
            )
            print(
                "log:",
                " ".join(
                    f"{key}={log['event_counts'].get(key, 0)}"
                    for key in ("sample_completed", "sample_failed", "sample_skipped", "cache_hit", "cache_miss")
                ),
            )
            if report["issues"]:
                for issue in report["issues"]:
                    print(f"issue: {issue}")
    return 0 if all(report["ok"] for report in reports) else 1


__all__ = [
    "EXPECTED_CACHE_PHASE_ORDER",
    "RunBundle",
    "build_parser",
    "load_run_bundle",
    "main",
    "summarize_run_log",
    "summarize_state_metrics",
    "validate_run_bundle",
    "validate_run_dir",
]
