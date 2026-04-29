from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_tools.analyze_failures import analyze_failures_bundle
from scripts.run_tools.common import load_run_bundle
from scripts.run_tools.verify_run import Expectations, verify_run_bundle


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def _write_jsonl(path: Path, payloads: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(payload, ensure_ascii=False) for payload in payloads) + "\n")


def _successful_run(tmp_path: Path) -> Path:
    run_dir = tmp_path / "runs" / "paper_mevis_v1_main" / "tool_ok"
    summary = {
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
        "retry_total_count": 2,
        "retry_selected_count": 2,
        "retry_skipped_completed": 0,
        "retry_skipped_missing_gt": 0,
        "retry_skipped_failed": 0,
        "retry_skipped_pending": 0,
        "retry_skipped_result_only": 0,
        "cache_enabled": True,
        "cache_execution": "batch_phases",
        "cache_phase_order": ["qframe_scores", "stage1_plans", "clip_masks", "full_masks", "metrics"],
        "cache_hits": 10,
        "cache_misses": 0,
        "cache_refreshed": 0,
        "qframe_cached": 2,
        "stage1_cached": 2,
        "clip_mask_cached": 2,
        "full_mask_cached": 2,
        "metrics_cached": 2,
        "J": 0.6,
        "F": 0.8,
        "J&F": 0.7,
    }
    state = {
        "selected": ["mevis/a/0", "mevis/a/1"],
        "completed": ["mevis/a/0", "mevis/a/1"],
        "metrics": {
            "mevis/a/0": {"J": 0.5, "F": 0.7, "J&F": 0.6},
            "mevis/a/1": {"J": 0.7, "F": 0.9, "J&F": 0.8},
        },
        "skips": {},
    }
    metrics = [
        {"sample_key": "mevis/a/0", "dataset": "mevis", "video": "a", "exp_id": "0", "J": 0.5, "F": 0.7, "J&F": 0.6},
        {"sample_key": "mevis/a/1", "dataset": "mevis", "video": "a", "exp_id": "1", "J": 0.7, "F": 0.9, "J&F": 0.8},
    ]
    logs = [
        {"ts": "2026-04-29T00:00:00+00:00", "event": "run_start", "stage": "stage2", "retry_mode": "none", "selected_count": 2, "execution_count": 2},
        {"ts": "2026-04-29T00:00:00+00:00", "event": "retry_selection", "retry_total_count": 2, "retry_selected_count": 2, "retry_skipped_completed": 0, "retry_skipped_missing_gt": 0, "retry_skipped_failed": 0, "retry_skipped_pending": 0, "retry_skipped_result_only": 0},
        {"ts": "2026-04-29T00:00:00+00:00", "event": "stage_start", "stage": "stage2", "sample_count": 2, "cache_enabled": True},
    ]
    for key in ("mevis/a/0", "mevis/a/1"):
        logs.extend(
            [
                {"ts": "2026-04-29T00:00:00+00:00", "event": "cache_hit", "stage": "qframe_scores", "kind": "qframe", "key": key},
                {"ts": "2026-04-29T00:00:00+00:00", "event": "cache_hit", "stage": "stage1_plans", "kind": "stage1", "key": key},
                {"ts": "2026-04-29T00:00:00+00:00", "event": "cache_hit", "stage": "clip_masks", "kind": "clip_mask", "key": key},
                {"ts": "2026-04-29T00:00:00+00:00", "event": "cache_hit", "stage": "full_masks", "kind": "full_mask", "key": key},
                {"ts": "2026-04-29T00:00:00+00:00", "event": "cache_hit", "stage": "metrics", "kind": "metrics", "key": key},
                {"ts": "2026-04-29T00:00:00+00:00", "event": "sample_completed", "stage": "stage2", "key": key},
            ]
        )
    logs.append({"ts": "2026-04-29T00:00:00+00:00", "event": "stage_end", "stage": "stage2", "completed": 2, "failed": 0, "missing_gt": 0})
    _write_json(run_dir / "summary.json", summary)
    _write_json(run_dir / "state.json", state)
    _write_jsonl(run_dir / "metrics.jsonl", metrics)
    _write_jsonl(run_dir / "logs" / "run.log", logs)
    return run_dir


def _failing_run(tmp_path: Path) -> Path:
    run_dir = tmp_path / "runs" / "paper_mevis_v1_main" / "tool_fail"
    state = {
        "selected": ["mevis/a/0", "mevis/a/1", "mevis/a/2"],
        "completed": ["mevis/a/0", "mevis/a/1", "mevis/a/2"],
        "metrics": {
            "mevis/a/0": {"J": 0.5, "F": 0.5, "J&F": 0.5},
        },
        "skips": {
            "mevis/a/1": "missing_gt",
            "mevis/a/2": "stage2_failed:RuntimeError:backend failed",
        },
    }
    logs = [
        {"ts": "2026-04-29T00:00:00+00:00", "event": "run_start", "stage": "stage2", "retry_mode": "missing", "selected_count": 3, "execution_count": 3},
        {"ts": "2026-04-29T00:00:00+00:00", "event": "sample_completed", "stage": "stage2", "key": "mevis/a/0"},
        {"ts": "2026-04-29T00:00:00+00:00", "event": "sample_skipped", "stage": "stage2", "key": "mevis/a/1", "reason": "missing_gt"},
        {"ts": "2026-04-29T00:00:00+00:00", "event": "sample_failed", "stage": "stage2", "key": "mevis/a/2", "error_type": "RuntimeError", "error_message": "backend failed"},
    ]
    _write_json(run_dir / "state.json", state)
    _write_jsonl(run_dir / "logs" / "run.log", logs)
    return run_dir


def test_verify_run_cli_accepts_consistent_run(tmp_path: Path) -> None:
    run_dir = _successful_run(tmp_path)

    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_tools/verify_run.py",
            "--json",
            "--expect-stage2-completed",
            "2",
            "--expect-stage2-failed",
            "0",
            "--expect-metrics-count",
            "2",
            "--expect-cache-hits",
            "10",
            "--expect-cache-misses",
            "0",
            str(run_dir),
        ],
        cwd=Path.cwd(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    payload = json.loads(result.stdout)
    report = payload["runs"][0]
    assert report["ok"] is True
    assert report["summary"]["stage2_completed"] == 2
    assert report["metrics"]["summary"]["count"] == 2
    assert report["log"]["event_counts"]["cache_hit"] == 10


def test_verify_run_reports_mismatch(tmp_path: Path) -> None:
    run_dir = _successful_run(tmp_path)
    summary = json.loads((run_dir / "summary.json").read_text())
    summary["metrics_count"] = 1
    _write_json(run_dir / "summary.json", summary)

    bundle = load_run_bundle(run_dir, require_summary=True, require_state=True, require_metrics=True, require_log=True)
    report = verify_run_bundle(bundle, Expectations(metrics_count=2))

    assert report["ok"] is False
    assert any("summary.metrics_count" in issue for issue in report["issues"])


def test_analyze_failures_cli_reports_failure_classes(tmp_path: Path) -> None:
    run_dir = _failing_run(tmp_path)

    result = subprocess.run(
        [sys.executable, "scripts/run_tools/analyze_failures.py", "--json", str(run_dir)],
        cwd=Path.cwd(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    payload = json.loads(result.stdout)
    report = payload["runs"][0]
    assert report["ok"] is True
    assert report["failure_category_counts"] == {"missing_gt": 1, "stage2_failed": 1}
    assert report["error_type_counts"] == {"RuntimeError": 1}
    assert sorted(report["failed_sample_keys"]) == ["mevis/a/1", "mevis/a/2"]


def test_analyze_failures_flags_bad_artifacts(tmp_path: Path) -> None:
    run_dir = _failing_run(tmp_path)
    (run_dir / "state.json").write_text("{")

    bundle = load_run_bundle(run_dir, require_summary=False, require_state=True, require_metrics=False, require_log=True)
    report = analyze_failures_bundle(bundle)

    assert report["ok"] is False
    assert any("state.json" in issue for issue in report["issues"])
