from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from coast.reports.failures import collect_failure_records
from coast.reports.run_validation import EXPECTED_CACHE_PHASE_ORDER, validate_run_dir
from coast.tracking import RunState


def _write_metrics_jsonl(run_dir: Path, metrics: dict[str, dict[str, float]]) -> None:
    metrics_path = run_dir / "metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for key, metric in metrics.items():
        lines.append(
            json.dumps(
                {
                    "sample_key": key,
                    "dataset": "mevis",
                    "video": key.split("/")[1] if "/" in key else "vid",
                    "exp_id": key.split("/")[-1],
                    "J": metric["J"],
                    "F": metric["F"],
                    "J&F": metric["J&F"],
                    "mask_path": f"artifacts/{key.replace('/', '_')}.npy",
                },
                ensure_ascii=False,
            )
        )
    metrics_path.write_text("\n".join(lines) + "\n")


def _write_run_log(run_dir: Path, entries: list[dict[str, object]]) -> None:
    log_path = run_dir / "logs" / "run.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(json.dumps(entry, ensure_ascii=False) for entry in entries) + "\n")


def _write_state(run_dir: Path, *, selected: list[str], metrics: dict[str, dict[str, float]], skips: dict[str, str] | None = None) -> RunState:
    state = RunState(run_dir / "state.json", selected=selected)
    for key, metric in metrics.items():
        state.record_metric(key, metric)
    for key, reason in (skips or {}).items():
        state.record_skip(key, reason)
    state.save()
    return state


def _write_summary(run_dir: Path, summary: dict[str, object]) -> None:
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))


def _build_clean_run(run_dir: Path) -> None:
    selected = ["mevis/vid1/0", "mevis/vid1/1"]
    metrics = {
        "mevis/vid1/0": {"J": 0.2, "F": 0.4, "J&F": 0.3},
        "mevis/vid1/1": {"J": 0.4, "F": 0.6, "J&F": 0.5},
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_state(run_dir, selected=selected, metrics=metrics)
    _write_metrics_jsonl(run_dir, metrics)
    _write_run_log(
        run_dir,
        [
            {"ts": "2026-04-29T06:00:00+00:00", "event": "run_start", "stage": "stage2"},
            {"ts": "2026-04-29T06:00:01+00:00", "event": "stage_start", "stage": "stage2", "sample_count": 2, "cache_enabled": True},
            {"ts": "2026-04-29T06:00:02+00:00", "event": "sample_completed", "stage": "stage2", "key": "mevis/vid1/0"},
            {"ts": "2026-04-29T06:00:03+00:00", "event": "sample_completed", "stage": "stage2", "key": "mevis/vid1/1"},
            {"ts": "2026-04-29T06:00:04+00:00", "event": "stage_end", "stage": "stage2", "completed": 2, "failed": 0, "missing_gt": 0},
        ],
    )
    _write_summary(
        run_dir,
        {
            "count": 2,
            "execution_count": 2,
            "stage": "stage2",
            "stage1_completed": 2,
            "stage1_failed": 0,
            "stage2_completed": 2,
            "stage2_failed": 0,
            "stage2_backend": "sa2va",
            "sam2_enabled": True,
            "metrics_count": 2,
            "missing_gt": 0,
            "method": "coast_paper61_7",
            "scoring_mode": "qframe",
            "retry_mode": "none",
            "cache_execution": "batch_phases",
            "cache_phase_order": EXPECTED_CACHE_PHASE_ORDER,
            "cache_hits": 0,
            "cache_misses": 0,
            "qframe_cached": 0,
            "stage1_cached": 0,
            "clip_mask_cached": 0,
            "full_mask_cached": 0,
            "metrics_cached": 0,
            "J": 0.3,
            "F": 0.5,
            "J&F": 0.4,
        },
    )


def test_verify_run_reports_clean_run(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    run_dir = tmp_path / "runs" / "paper_mevis_v1_main" / "clean"
    _build_clean_run(run_dir)

    report = validate_run_dir(run_dir)
    assert report["ok"] is True
    assert report["status"] == "complete"
    assert report["issues"] == []

    result = subprocess.run(
        [sys.executable, "scripts/reports/verify_run.py", str(run_dir), "--json"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    payload = json.loads(result.stdout)
    assert payload["runs"][0]["ok"] is True
    assert payload["runs"][0]["status"] == "complete"


def test_verify_run_detects_metric_mismatch(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    run_dir = tmp_path / "runs" / "paper_mevis_v1_main" / "mismatch"
    _build_clean_run(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text())
    summary["metrics_count"] = 1
    _write_summary(run_dir, summary)

    report = validate_run_dir(run_dir)
    assert report["ok"] is False
    assert any("metrics_count" in issue for issue in report["issues"])

    result = subprocess.run(
        [sys.executable, "scripts/reports/verify_run.py", str(run_dir), "--json"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload["runs"][0]["ok"] is False
    assert any("metrics_count" in issue for issue in payload["runs"][0]["issues"])


def test_verify_run_marks_incomplete_run(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    run_dir = tmp_path / "runs" / "paper_mevis_v1_main" / "incomplete"
    _build_clean_run(run_dir)
    log_entries = [
        {"ts": "2026-04-29T06:00:00+00:00", "event": "run_start", "stage": "stage2"},
        {"ts": "2026-04-29T06:00:01+00:00", "event": "stage_start", "stage": "stage2", "sample_count": 2, "cache_enabled": True},
        {"ts": "2026-04-29T06:00:02+00:00", "event": "sample_completed", "stage": "stage2", "key": "mevis/vid1/0"},
        {"ts": "2026-04-29T06:00:03+00:00", "event": "sample_completed", "stage": "stage2", "key": "mevis/vid1/1"},
    ]
    _write_run_log(run_dir, log_entries)

    report = validate_run_dir(run_dir)
    assert report["ok"] is False
    assert report["status"] == "incomplete"
    assert any("incomplete" in issue or "stage_end" in issue for issue in report["issues"])

    result = subprocess.run(
        [sys.executable, "scripts/reports/verify_run.py", str(run_dir), "--json"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload["runs"][0]["status"] == "incomplete"


def test_analyze_failures_collects_error_categories(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    run_dir = tmp_path / "runs" / "paper_mevis_v1_main" / "failures"
    run_dir.mkdir(parents=True, exist_ok=True)
    selected = ["mevis/vid1/0", "mevis/vid1/1", "mevis/vid1/2"]
    skips = {
        "mevis/vid1/0": "stage1_failed:RuntimeError:bad score",
        "mevis/vid1/1": "stage2_failed:ValueError:mask invalid",
        "mevis/vid1/2": "missing_gt",
    }
    _write_state(run_dir, selected=selected, metrics={}, skips=skips)
    _write_run_log(
        run_dir,
        [
            {"ts": "2026-04-29T06:01:00+00:00", "event": "run_start", "stage": "stage2"},
            {"ts": "2026-04-29T06:01:01+00:00", "event": "sample_failed", "stage": "stage1", "key": "mevis/vid1/0", "error_type": "RuntimeError", "error_message": "bad score"},
            {"ts": "2026-04-29T06:01:02+00:00", "event": "sample_repair_failed", "stage": "stage2", "key": "mevis/vid1/1", "error_type": "ValueError", "error_message": "mask invalid"},
            {"ts": "2026-04-29T06:01:03+00:00", "event": "sample_skipped", "stage": "stage2", "key": "mevis/vid1/2", "reason": "missing_gt"},
        ],
    )

    report = collect_failure_records(run_dir)
    assert report["ok"] is True
    assert report["counts"]["by_stage"] == {"stage1": 1, "stage2": 2}
    assert report["counts"]["by_failure_kind"] == {
        "sample_failed": 1,
        "sample_repair_failed": 1,
        "sample_skipped": 1,
    }
    assert report["counts"]["by_reason"]["missing_gt"] == 1
    assert "missing_gt" not in report["counts"]["by_error_type"]
    assert any(record["sample_key"] == "mevis/vid1/2" and record["failure_kind"] == "sample_skipped" and record["reason"] == "missing_gt" for record in report["records"])

    result = subprocess.run(
        [sys.executable, "scripts/reports/analyze_failures.py", str(run_dir), "--json"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    payload = json.loads(result.stdout)
    script_report = payload["runs"][0]
    assert script_report["ok"] is True
    assert script_report["counts"]["by_failure_kind"]["sample_repair_failed"] == 1
    assert script_report["counts"]["by_reason"]["missing_gt"] == 1
    assert any(record["sample_key"] == "mevis/vid1/1" and record["failure_kind"] == "sample_repair_failed" for record in script_report["records"])
