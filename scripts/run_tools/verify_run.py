from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.run_tools.common import EXPECTED_CACHE_PHASE_ORDER, RunBundle, load_run_bundle, summarize_run_log, summarize_state_metrics  # noqa: E402


@dataclass(frozen=True)
class Expectations:
    stage2_completed: int | None = None
    stage2_failed: int | None = None
    metrics_count: int | None = None
    cache_hits: int | None = None
    cache_misses: int | None = None


def _compare_float(expected: float, actual: float, *, tolerance: float = 1e-9) -> bool:
    return math.isclose(expected, actual, rel_tol=tolerance, abs_tol=tolerance)


def _add_issue(issues: list[str], message: str) -> None:
    issues.append(message)


def _verify_expectations(summary: dict[str, Any], issues: list[str], expectations: Expectations | None) -> None:
    if expectations is None:
        return
    for field_name in ("stage2_completed", "stage2_failed", "metrics_count", "cache_hits", "cache_misses"):
        expected = getattr(expectations, field_name)
        if expected is None:
            continue
        actual = summary.get(field_name)
        if actual != expected:
            _add_issue(issues, f"summary.{field_name}={actual!r} != expected {expected!r}")


def _compare_named_counts(
    *,
    issues: list[str],
    summary: dict[str, Any],
    log_summary: dict[str, Any],
    mapping: dict[str, tuple[str, str]],
) -> None:
    cache_stage_kind_counts = log_summary["cache_stage_kind_counts"]
    for summary_key, (stage, kind) in mapping.items():
        expected = summary.get(summary_key)
        actual = cache_stage_kind_counts.get(f"cache_hit:{stage}:{kind}")
        if expected is None:
            continue
        if actual != expected:
            _add_issue(issues, f"summary.{summary_key}={expected!r} != cache_hit:{stage}:{kind}={actual!r}")


def verify_run_bundle(bundle: RunBundle, expectations: Expectations | None = None) -> dict[str, Any]:
    issues = list(bundle.issues)
    summary = bundle.summary or {}
    state = bundle.state
    log_summary = summarize_run_log(bundle.log_entries)
    metrics_summary = summarize_state_metrics(state)

    if bundle.summary is None:
        _add_issue(issues, "summary.json: missing or invalid")
    if state is None:
        _add_issue(issues, "state.json: missing or invalid")
    if not bundle.metrics_lines:
        _add_issue(issues, "metrics.jsonl: missing or empty")
    if not bundle.log_entries:
        _add_issue(issues, "logs/run.log: missing or empty")

    if summary:
        _verify_expectations(summary, issues, expectations)
        selected_count = len(state.selected) if state is not None else None
        completed_count = len(state.completed) if state is not None else None
        metrics_count = len(state.metrics) if state is not None else None
        skips_count = len(state.skips) if state is not None else None

        if selected_count is not None and summary.get("count") != selected_count:
            _add_issue(issues, f"summary.count={summary.get('count')!r} != state.selected={selected_count!r}")
        if selected_count is not None and summary.get("execution_count") != selected_count:
            _add_issue(issues, f"summary.execution_count={summary.get('execution_count')!r} != state.selected={selected_count!r}")
        if completed_count is not None and summary.get("execution_count") != completed_count:
            _add_issue(issues, f"summary.execution_count={summary.get('execution_count')!r} != state.completed={completed_count!r}")
        if metrics_count is not None and summary.get("metrics_count") != metrics_count:
            _add_issue(issues, f"summary.metrics_count={summary.get('metrics_count')!r} != state.metrics={metrics_count!r}")
        if skips_count is not None and summary.get("execution_count") is not None and summary.get("metrics_count") is not None:
            expected_skips = summary["execution_count"] - summary["metrics_count"]
            if skips_count != expected_skips:
                _add_issue(issues, f"state.skips={skips_count!r} != execution_count - metrics_count={expected_skips!r}")

        if summary.get("stage1_completed") is not None and summary.get("stage1_failed") is not None and summary.get("execution_count") is not None:
            if summary["stage1_completed"] + summary["stage1_failed"] != summary["execution_count"]:
                _add_issue(issues, "stage1_completed + stage1_failed does not match execution_count")
        if summary.get("stage2_completed") is not None and summary.get("stage2_failed") is not None and summary.get("execution_count") is not None:
            if summary["stage2_completed"] + summary["stage2_failed"] != summary["execution_count"]:
                _add_issue(issues, "stage2_completed + stage2_failed does not match execution_count")
        if summary.get("stage2_completed") is not None and summary.get("missing_gt") is not None and summary.get("metrics_count") is not None:
            if summary["stage2_completed"] - summary["missing_gt"] != summary["metrics_count"]:
                _add_issue(issues, "stage2_completed - missing_gt does not match metrics_count")

        if summary.get("J") is not None and metrics_summary.get("J") is not None and not _compare_float(float(summary["J"]), float(metrics_summary["J"])):
            _add_issue(issues, "summary.J does not match computed metric summary")
        if summary.get("F") is not None and metrics_summary.get("F") is not None and not _compare_float(float(summary["F"]), float(metrics_summary["F"])):
            _add_issue(issues, "summary.F does not match computed metric summary")
        if summary.get("J&F") is not None and metrics_summary.get("J&F") is not None and not _compare_float(float(summary["J&F"]), float(metrics_summary["J&F"])):
            _add_issue(issues, "summary.J&F does not match computed metric summary")

        if summary.get("cache_execution") is not None and summary.get("cache_execution") != "batch_phases":
            _add_issue(issues, f"summary.cache_execution={summary.get('cache_execution')!r} != 'batch_phases'")
        if summary.get("cache_phase_order") is not None and list(summary["cache_phase_order"]) != EXPECTED_CACHE_PHASE_ORDER:
            _add_issue(issues, "summary.cache_phase_order does not match expected batch phase order")

        cached_total = sum(int(summary.get(field, 0) or 0) for field in ("qframe_cached", "stage1_cached", "clip_mask_cached", "full_mask_cached", "metrics_cached"))
        if summary.get("cache_hits") is not None and cached_total != summary["cache_hits"]:
            _add_issue(issues, "summary.cache_hits does not match cached field totals")

        logged_cache_hits = log_summary["cache_counts"].get("cache_hit", 0)
        expected_logged_hits = sum(int(summary.get(field, 0) or 0) for field in ("qframe_cached", "clip_mask_cached", "full_mask_cached", "metrics_cached"))
        stage1_logged_hits = log_summary["cache_stage_counts"].get("cache_hit:stage1_plans", 0)
        if logged_cache_hits != expected_logged_hits + stage1_logged_hits:
            _add_issue(issues, "cache_hit log events do not match logged cache stages")

        if summary.get("cache_misses") is not None and summary.get("stage1_completed") is not None and summary.get("stage1_cached") is not None:
            expected_misses = int(summary["stage1_completed"]) - int(summary["stage1_cached"]) + log_summary["cache_counts"].get("cache_miss", 0)
            if summary["cache_misses"] != expected_misses:
                _add_issue(issues, "summary.cache_misses does not match expected cache miss total")

        if summary.get("stage2_completed") is not None:
            sample_completed = log_summary["event_counts"].get("sample_completed", 0)
            sample_skipped = log_summary["sample_skipped_by_reason"].get("missing_gt", 0)
            if summary["stage2_completed"] != sample_completed + sample_skipped:
                _add_issue(issues, "stage2_completed does not match sample_completed + missing_gt log events")
        if summary.get("stage2_failed") is not None and log_summary["event_counts"].get("sample_failed", 0) != summary["stage2_failed"]:
            _add_issue(issues, "summary.stage2_failed does not match sample_failed log events")
        if summary.get("missing_gt") is not None and log_summary["sample_skipped_by_reason"].get("missing_gt", 0) != summary["missing_gt"]:
            _add_issue(issues, "summary.missing_gt does not match sample_skipped(missing_gt) log events")

        _compare_named_counts(
            issues=issues,
            summary=summary,
            log_summary=log_summary,
            mapping={
                "qframe_cached": ("qframe_scores", "qframe"),
                "clip_mask_cached": ("clip_masks", "clip_mask"),
                "full_mask_cached": ("full_masks", "full_mask"),
                "metrics_cached": ("metrics", "metrics"),
            },
        )

    ok = not issues
    return {
        "run_dir": str(bundle.run_dir),
        "ok": ok,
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
            "sample_skipped_by_reason": log_summary["sample_skipped_by_reason"],
        },
    }


def _jsonable_report(report: dict[str, Any]) -> dict[str, Any]:
    log = report.get("log") or {}
    return {
        "run_dir": report.get("run_dir"),
        "ok": report.get("ok"),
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
    parser.add_argument("--expect-stage2-completed", type=int, default=None)
    parser.add_argument("--expect-stage2-failed", type=int, default=None)
    parser.add_argument("--expect-metrics-count", type=int, default=None)
    parser.add_argument("--expect-cache-hits", type=int, default=None)
    parser.add_argument("--expect-cache-misses", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    expectations = Expectations(
        stage2_completed=args.expect_stage2_completed,
        stage2_failed=args.expect_stage2_failed,
        metrics_count=args.expect_metrics_count,
        cache_hits=args.expect_cache_hits,
        cache_misses=args.expect_cache_misses,
    )
    reports = [
        verify_run_bundle(
            load_run_bundle(
                Path(run).expanduser(),
                require_summary=True,
                require_state=True,
                require_metrics=True,
                require_log=True,
            ),
            expectations=expectations,
        )
        for run in args.runs
    ]
    if args.json:
        print(json.dumps({"runs": [_jsonable_report(report) for report in reports]}, indent=2, ensure_ascii=False))
    else:
        for report in reports:
            print(f"=== {report['run_dir']} ===")
            print("OK" if report["ok"] else "ISSUES")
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


if __name__ == "__main__":
    raise SystemExit(main())
