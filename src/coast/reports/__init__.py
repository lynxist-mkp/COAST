from __future__ import annotations

import json
from pathlib import Path

from coast.evaluation import summarize_metrics
from coast.tracking import RunState


def analyze_runs(run_paths: list[Path]) -> dict[str, object]:
    summaries: dict[str, object] = {}
    for path in run_paths:
        state_path = path / "state.json" if path.is_dir() else path
        if not state_path.exists():
            continue
        state = RunState.load(state_path)
        summaries[str(path)] = summarize_metrics(state.metrics)
    return summaries


def write_summary(path: Path, summary: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))


__all__ = ["analyze_runs", "write_summary"]
