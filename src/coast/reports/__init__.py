from __future__ import annotations

import json
from statistics import mean
from pathlib import Path

from coast.tracking import RunState

from .failures import collect_failure_records
from .run_validation import EXPECTED_CACHE_PHASE_ORDER, validate_run_dir


def _summarize_metrics(metrics: dict[str, dict[str, float]]) -> dict[str, float | int]:
    if not metrics:
        return {"count": 0}
    return {
        "count": len(metrics),
        "J": mean(item.get("J", 0.0) for item in metrics.values()),
        "F": mean(item.get("F", 0.0) for item in metrics.values()),
        "J&F": mean(item.get("J&F", 0.0) for item in metrics.values()),
    }


def analyze_runs(run_paths: list[Path]) -> dict[str, object]:
    summaries: dict[str, object] = {}
    for path in run_paths:
        state_path = path / "state.json" if path.is_dir() else path
        if not state_path.exists():
            continue
        state = RunState.load(state_path)
        summaries[str(path)] = _summarize_metrics(state.metrics)
    return summaries


def write_summary(path: Path, summary: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))


__all__ = [
    "EXPECTED_CACHE_PHASE_ORDER",
    "analyze_runs",
    "collect_failure_records",
    "validate_run_dir",
    "write_summary",
]
