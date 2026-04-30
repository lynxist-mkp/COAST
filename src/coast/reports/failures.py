from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from coast.tracking import RunState

from .run_validation import load_run_bundle, summarize_run_log


def classify_skip_reason(reason: str) -> str:
    if reason == "missing_gt":
        return "missing_gt"
    if reason.startswith("stage1_failed"):
        return "stage1_failed"
    if reason.startswith("stage2_failed"):
        return "stage2_failed"
    return "other"


def _split_reason(reason: str) -> tuple[str, str | None, str | None]:
    if reason == "missing_gt":
        return "stage2", None, None
    parts = reason.split(":", 2)
    if len(parts) == 3 and parts[0] in {"stage1_failed", "stage2_failed"}:
        stage = "stage1" if parts[0] == "stage1_failed" else "stage2"
        return stage, parts[1] or None, parts[2] or None
    return "unknown", None, None


def _latest_failure_event(entries: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    matches = [entry for entry in entries if str(entry.get("key") or "") == key]
    if not matches:
        return None
    return dict(matches[-1])


def _record_from_reason(key: str, reason: str, log_entry: dict[str, Any] | None = None) -> dict[str, Any]:
    stage, error_type, error_message = _split_reason(reason)
    failure_kind = "sample_skipped" if reason == "missing_gt" else "sample_failed"
    source = "state" if log_entry is None else "state+log"
    if log_entry is not None:
        stage = str(log_entry.get("stage") or stage)
        failure_kind = str(log_entry.get("event") or failure_kind)
        error_type = log_entry.get("error_type") if log_entry.get("error_type") is not None else error_type
        error_message = log_entry.get("error_message") if log_entry.get("error_message") is not None else error_message
    return {
        "sample_key": key,
        "stage": stage,
        "failure_kind": failure_kind,
        "reason": reason,
        "error_type": error_type,
        "error_message": error_message,
        "source": source,
    }


def _record_from_log_entry(entry: dict[str, Any]) -> dict[str, Any]:
    key = str(entry.get("key") or "")
    reason = str(entry.get("reason") or "")
    if not reason and entry.get("event") == "sample_skipped":
        reason = "missing_gt"
    if not reason:
        error_type = entry.get("error_type")
        error_message = entry.get("error_message")
        stage = str(entry.get("stage") or "unknown")
        reason = f"{stage}_failed:{error_type or 'unknown'}:{error_message or ''}"
    return _record_from_reason(key, reason, dict(entry))


def collect_failure_records(run_dir: Path) -> dict[str, Any]:
    bundle = load_run_bundle(Path(run_dir).expanduser(), require_state=True, require_log=True)
    state: RunState | None = bundle.state
    issues = list(bundle.issues)
    log_summary = summarize_run_log(bundle.log_entries)
    records: list[dict[str, Any]] = []
    covered_keys: set[str] = set()
    log_by_key = {
        key: _latest_failure_event(bundle.log_entries, key)
        for key in {str(entry.get("key") or "") for entry in bundle.log_entries if entry.get("event") in {"sample_failed", "sample_repair_failed", "sample_skipped"}}
    }

    if state is None:
        issues.append("state.json: missing or invalid")
    if not bundle.log_entries:
        issues.append("logs/run.log: missing or empty")

    if state is not None:
        for key, reason in state.skips.items():
            record = _record_from_reason(key, reason, log_by_key.get(key))
            records.append(record)
            covered_keys.add(key)

    for key, entry in log_by_key.items():
        if key in covered_keys or entry is None:
            continue
        records.append(_record_from_log_entry(entry))

    records.sort(key=lambda item: (str(item["stage"]), str(item["failure_kind"]), str(item["sample_key"])))

    stage_counts: Counter[str] = Counter()
    failure_kind_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    error_type_counts: Counter[str] = Counter()
    for record in records:
        stage_counts[str(record["stage"])] += 1
        failure_kind_counts[str(record["failure_kind"])] += 1
        reason_counts[str(record["reason"])] += 1
        if record.get("error_type"):
            error_type_counts[str(record["error_type"])] += 1

    return {
        "run_dir": str(bundle.run_dir),
        "ok": not issues,
        "issues": issues,
        "records": records,
        "counts": {
            "by_stage": dict(stage_counts),
            "by_failure_kind": dict(failure_kind_counts),
            "by_reason": dict(reason_counts),
            "by_error_type": dict(error_type_counts),
        },
        "selected_count": len(state.selected) if state is not None else 0,
        "completed_count": len(state.completed) if state is not None else 0,
        "log": {
            "event_counts": log_summary["event_counts"],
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
        "selected_count": report.get("selected_count"),
        "completed_count": report.get("completed_count"),
        "records": report.get("records") or [],
        "counts": report.get("counts") or {},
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
    reports = [collect_failure_records(Path(run)) for run in args.runs]
    if args.json:
        print(json.dumps({"runs": [_jsonable_report(report) for report in reports]}, indent=2, ensure_ascii=False))
    else:
        for report in reports:
            print(f"=== {report['run_dir']} ===")
            print("OK" if report["ok"] else "ISSUES")
            counts = report.get("counts") or {}
            print(
                "stages:",
                " ".join(f"{key}={value}" for key, value in sorted((counts.get("by_stage") or {}).items())),
            )
            print(
                "kinds:",
                " ".join(f"{key}={value}" for key, value in sorted((counts.get("by_failure_kind") or {}).items())),
            )
            print(
                "errors:",
                " ".join(f"{key}={value}" for key, value in sorted((counts.get("by_error_type") or {}).items())),
            )
            if report["records"]:
                for record in report["records"]:
                    print(
                        "failure:",
                        " ".join(
                            f"{key}={record[key]}"
                            for key in ("sample_key", "stage", "failure_kind", "reason", "error_type", "error_message")
                            if record.get(key) not in {None, ""}
                        ),
                    )
            else:
                print("no failures")
            if report["issues"]:
                for issue in report["issues"]:
                    print(f"issue: {issue}")
    return 0 if all(report["ok"] for report in reports) else 1


__all__ = [
    "build_parser",
    "classify_skip_reason",
    "collect_failure_records",
    "main",
]
