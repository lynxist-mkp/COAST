from __future__ import annotations

from pathlib import Path

from coast.tracking import RunState


def test_run_state_resume_deduplicates_metrics_and_keeps_skips(tmp_path: Path) -> None:
    state_path = tmp_path / "state.json"
    state = RunState(state_path, selected=["mevis/a/0", "mevis/a/1"])
    state.record_metric("mevis/a/0", {"J": 0.5, "F": 0.7, "J&F": 0.6})
    state.record_skip("mevis/a/1", "missing_gt")
    state.save()

    resumed = RunState.load(state_path)
    resumed.record_metric("mevis/a/0", {"J": 0.9, "F": 0.9, "J&F": 0.9})
    resumed.save()

    final = RunState.load(state_path)
    assert final.completed == ["mevis/a/0", "mevis/a/1"]
    assert final.metrics["mevis/a/0"]["J&F"] == 0.9
    assert final.skips["mevis/a/1"] == "missing_gt"
