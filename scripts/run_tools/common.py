from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from coast.evaluation import summarize_metrics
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


def classify_skip_reason(reason: str) -> str:
    if reason == "missing_gt":
        return "missing_gt"
    if reason.startswith("stage1_failed"):
        return "stage1_failed"
    if reason.startswith("stage2_failed"):
        return "stage2_failed"
    return "other"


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
        elif event == "sample_skipped":
            sample_skipped_by_reason[str(entry.get("reason") or "unknown")] += 1

    return {
        "event_counts": dict(event_counts),
        "cache_counts": dict(cache_counts),
        "cache_stage_counts": dict(cache_stage_counts),
        "cache_stage_kind_counts": dict(cache_stage_kind_counts),
        "sample_failed_by_error": dict(sample_failed_by_error),
        "sample_failed_by_stage": dict(sample_failed_by_stage),
        "sample_skipped_by_reason": dict(sample_skipped_by_reason),
        "stage_start": stage_start,
        "stage_end": stage_end,
        "retry_selection": retry_selection,
        "run_start": run_start,
    }


def summarize_state_metrics(state: RunState | None) -> dict[str, float | int]:
    if state is None:
        return {"count": 0}
    return summarize_metrics(state.metrics)


def summarize_failure_records(state: RunState | None) -> list[dict[str, str]]:
    if state is None:
        return []
    records: list[dict[str, str]] = []
    for key, reason in state.skips.items():
        records.append(
            {
                "key": key,
                "category": classify_skip_reason(reason),
                "reason": reason,
            }
        )
    return records


def counter_to_dict(counter: Counter[str]) -> dict[str, int]:
    return {key: int(value) for key, value in counter.items()}


__all__ = [
    "EXPECTED_CACHE_PHASE_ORDER",
    "RunBundle",
    "classify_skip_reason",
    "counter_to_dict",
    "load_run_bundle",
    "summarize_failure_records",
    "summarize_run_log",
    "summarize_state_metrics",
]

