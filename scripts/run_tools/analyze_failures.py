from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.run_tools.common import (  # noqa: E402
    counter_to_dict,
    load_run_bundle,
    summarize_failure_records,
    summarize_run_log,
)


def analyze_failures_bundle(bundle) -> dict[str, Any]:
    issues = list(bundle.issues)
    log_summary = summarize_run_log(bundle.log_entries)
    failure_records = summarize_failure_records(bundle.state)
    failure_category_counts: dict[str, int] = {}
    for record in failure_records:
        category = record["category"]
        failure_category_counts[category] = failure_category_counts.get(category, 0) + 1
    error_type_counts = log_summary["sample_failed_by_error"]
    failed_sample_keys = [record["key"] for record in failure_records]

    if bundle.state is None:
        issues.append("state.json: missing or invalid")
    if not bundle.log_entries:
        issues.append("logs/run.log: missing or empty")

    return {
        "run_dir": str(bundle.run_dir),
        "ok": not issues,
        "issues": issues,
        "selected_count": len(bundle.state.selected) if bundle.state is not None else 0,
        "completed_count": len(bundle.state.completed) if bundle.state is not None else 0,
        "failure_records": failure_records,
        "failure_category_counts": failure_category_counts,
        "failure_reason_counts": dict(bundle.state.skips) if bundle.state is not None else {},
        "error_type_counts": error_type_counts,
        "log": {
            "event_counts": log_summary["event_counts"],
            "sample_failed_by_stage": log_summary["sample_failed_by_stage"],
            "sample_skipped_by_reason": log_summary["sample_skipped_by_reason"],
        },
        "failed_sample_keys": failed_sample_keys,
    }


def _jsonable_report(report: dict[str, Any]) -> dict[str, Any]:
    log = report.get("log") or {}
    return {
        "run_dir": report.get("run_dir"),
        "ok": report.get("ok"),
        "issues": list(report.get("issues") or []),
        "selected_count": report.get("selected_count"),
        "completed_count": report.get("completed_count"),
        "failure_records": report.get("failure_records") or [],
        "failure_category_counts": report.get("failure_category_counts") or {},
        "failure_reason_counts": report.get("failure_reason_counts") or {},
        "error_type_counts": report.get("error_type_counts") or {},
        "failed_sample_keys": report.get("failed_sample_keys") or [],
        "log": {
            "event_counts": log.get("event_counts") or {},
            "sample_failed_by_stage": log.get("sample_failed_by_stage") or {},
            "sample_skipped_by_reason": log.get("sample_skipped_by_reason") or {},
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="analyze_failures", description="Summarize failures from COAST run artifacts.")
    parser.add_argument("runs", nargs="+", help="Run directories to analyze.")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of human-readable text.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    reports = [
        analyze_failures_bundle(
            load_run_bundle(
                Path(run).expanduser(),
                require_summary=False,
                require_state=True,
                require_metrics=False,
                require_log=True,
            )
        )
        for run in args.runs
    ]
    if args.json:
        print(json.dumps({"runs": [_jsonable_report(report) for report in reports]}, indent=2, ensure_ascii=False))
    else:
        for report in reports:
            print(f"=== {report['run_dir']} ===")
            print("OK" if report["ok"] else "ISSUES")
            print(
                "failures:",
                " ".join(f"{key}={value}" for key, value in sorted(report["failure_category_counts"].items())),
            )
            print(
                "errors:",
                " ".join(f"{key}={value}" for key, value in sorted(report["error_type_counts"].items())),
            )
            if report["failed_sample_keys"]:
                print("failed_samples:", ", ".join(report["failed_sample_keys"]))
            else:
                print("failed_samples: none")
            if report["issues"]:
                for issue in report["issues"]:
                    print(f"issue: {issue}")
    return 0 if all(report["ok"] for report in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())

