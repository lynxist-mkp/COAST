from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from coast.web.app import create_app
from coast.web.indexing import DEFAULT_OUTPUT_ROOT, WebRunIndexService
from coast.web.viewmodels import RunSummaryView, build_runs_page_context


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


def _write_state(
    run_dir: Path,
    *,
    selected: list[str],
    metrics: dict[str, dict[str, float]],
    skips: dict[str, str] | None = None,
) -> None:
    payload = {
        "selected": selected,
        "completed": list(metrics) + list((skips or {}).keys()),
        "metrics": metrics,
        "skips": skips or {},
    }
    (run_dir / "state.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def _write_summary(run_dir: Path, summary: dict[str, object]) -> None:
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))


def _write_samples_csv(run_dir: Path, rows: list[dict[str, str]]) -> None:
    lines = ["key,dataset,video,exp_id,frame_dir,sentence"]
    for row in rows:
        lines.append(
            ",".join(
                [
                    row["key"],
                    row["dataset"],
                    row["video"],
                    row["exp_id"],
                    row["frame_dir"],
                    json.dumps(row["sentence"], ensure_ascii=False),
                ]
            )
        )
    (run_dir / "samples.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_run(
    run_dir: Path,
    *,
    summary: dict[str, object],
    selected: list[str],
    metrics: dict[str, dict[str, float]],
    skips: dict[str, str] | None = None,
    log_entries: list[dict[str, object]] | None = None,
    samples: list[dict[str, str]] | None = None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_state(run_dir, selected=selected, metrics=metrics, skips=skips)
    if metrics:
        _write_metrics_jsonl(run_dir, metrics)
    if log_entries:
        _write_run_log(run_dir, log_entries)
    if samples:
        _write_samples_csv(run_dir, samples)
    _write_summary(run_dir, summary)


def test_index_service_builds_runs_from_real_artifacts_and_reuses_snapshot(tmp_path: Path, monkeypatch) -> None:
    output_root = tmp_path / "runs"
    cache_root = tmp_path / "cache"
    run_dir = output_root / "paper/mevis_v1_main" / "stage2_eval_0428"
    _build_run(
        run_dir,
        summary={
            "count": 2,
            "execution_count": 2,
            "stage": "stage2",
            "stage2_completed": 2,
            "stage2_failed": 0,
            "metrics_count": 2,
            "missing_gt": 0,
            "cache_hits": 12,
            "cache_misses": 3,
            "qframe_cached": 12,
            "stage1_cached": 0,
            "clip_mask_cached": 0,
            "full_mask_cached": 0,
            "metrics_cached": 0,
            "J": 0.3,
            "F": 0.5,
            "J&F": 0.4,
        },
        selected=["mevis/vid1/0", "mevis/vid1/1"],
        metrics={
            "mevis/vid1/0": {"J": 0.2, "F": 0.4, "J&F": 0.3},
            "mevis/vid1/1": {"J": 0.4, "F": 0.6, "J&F": 0.5},
        },
        log_entries=[
            {"ts": "2026-04-29T06:00:00+00:00", "event": "run_start", "stage": "stage2"},
            {"ts": "2026-04-29T06:00:01+00:00", "event": "stage_start", "stage": "stage2", "sample_count": 2},
            {"ts": "2026-04-29T06:00:02+00:00", "event": "sample_completed", "stage": "stage2", "key": "mevis/vid1/0"},
            {"ts": "2026-04-29T06:00:03+00:00", "event": "sample_completed", "stage": "stage2", "key": "mevis/vid1/1"},
            {"ts": "2026-04-29T06:00:04+00:00", "event": "stage_end", "stage": "stage2", "completed": 2, "failed": 0, "missing_gt": 0},
        ],
    )

    service = WebRunIndexService(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=3600)
    snapshot = service.refresh()

    assert snapshot.output_root == str(output_root)
    assert len(snapshot.runs) == 1
    run = snapshot.runs[0]
    assert run.run_id == "stage2_eval_0428"
    assert run.run_path == "paper/mevis_v1_main/stage2_eval_0428"
    assert run.status_key == "complete"
    assert run.metrics_count == 2
    assert run.failure_count == 0
    assert run.cache_summary == "12 hit / 3 miss"

    cached_snapshot = WebRunIndexService(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=3600)
    monkeypatch.setattr(
        cached_snapshot,
        "_build_snapshot",
        lambda: (_ for _ in ()).throw(AssertionError("unexpected rescan")),
    )
    cached = cached_snapshot.initialize()
    assert cached.runs[0].run_id == "stage2_eval_0428"


def test_index_service_indexes_global_failure_records(tmp_path: Path) -> None:
    output_root = tmp_path / "runs"
    cache_root = tmp_path / "cache"
    run_dir = output_root / "paper/mevis_v1_main" / "repair_retry_0426"
    _build_run(
        run_dir,
        summary={
            "count": 3,
            "execution_count": 3,
            "stage": "stage2",
            "stage2_completed": 2,
            "stage2_failed": 1,
            "metrics_count": 2,
            "missing_gt": 0,
            "J": 0.2,
            "F": 0.3,
            "J&F": 0.25,
        },
        selected=["mevis/vid1/0", "mevis/vid1/1", "mevis/vid1/2"],
        metrics={
            "mevis/vid1/0": {"J": 0.2, "F": 0.3, "J&F": 0.25},
            "mevis/vid1/1": {"J": 0.3, "F": 0.4, "J&F": 0.35},
        },
        skips={"mevis/vid1/2": "stage2_failed:ValueError:mask invalid"},
        log_entries=[
            {"ts": "2026-04-29T06:01:00+00:00", "event": "run_start", "stage": "stage2"},
            {"ts": "2026-04-29T06:01:01+00:00", "event": "sample_failed", "stage": "stage2", "key": "mevis/vid1/2", "error_type": "ValueError", "error_message": "mask invalid"},
            {"ts": "2026-04-29T06:01:02+00:00", "event": "stage_end", "stage": "stage2", "completed": 2, "failed": 1, "missing_gt": 0},
        ],
    )

    service = WebRunIndexService(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=3600)
    snapshot = service.refresh()

    assert len(snapshot.failures) == 1
    assert snapshot.failures[0].run_path == "paper/mevis_v1_main/repair_retry_0426"
    assert snapshot.failures[0].run_id == "repair_retry_0426"
    assert snapshot.failures[0].experiment == "paper/mevis_v1_main"
    assert snapshot.failures[0].sample_key == "mevis/vid1/2"
    assert snapshot.failures[0].stage == "stage2"
    assert snapshot.failures[0].failure_kind == "sample_failed"
    assert snapshot.failures[0].reason == "stage2_failed:ValueError:mask invalid"
    assert snapshot.failures[0].error_type == "ValueError"
    assert snapshot.failures[0].error_message == "mask invalid"


def test_index_service_indexes_sample_summary_records(tmp_path: Path) -> None:
    output_root = tmp_path / "runs"
    cache_root = tmp_path / "cache"
    frame_root = tmp_path / "frames" / "mevis" / "vid1"
    frame_root.mkdir(parents=True, exist_ok=True)
    run_dir = output_root / "paper/mevis_v1_main" / "repair_retry_0426"
    _build_run(
        run_dir,
        summary={
            "count": 3,
            "execution_count": 3,
            "stage": "stage2",
            "stage2_completed": 2,
            "stage2_failed": 1,
            "metrics_count": 2,
            "missing_gt": 0,
        },
        selected=["mevis/vid1/0", "mevis/vid1/1", "mevis/vid1/2"],
        metrics={
            "mevis/vid1/0": {"J": 0.2, "F": 0.3, "J&F": 0.25},
            "mevis/vid1/1": {"J": 0.3, "F": 0.4, "J&F": 0.35},
        },
        skips={"mevis/vid1/2": "stage2_failed:ValueError:mask invalid"},
        log_entries=[
            {"ts": "2026-04-29T06:01:01+00:00", "event": "sample_failed", "stage": "stage2", "key": "mevis/vid1/2", "error_type": "ValueError", "error_message": "mask invalid"},
        ],
        samples=[
            {"key": "mevis/vid1/0", "dataset": "mevis", "video": "vid1", "exp_id": "0", "frame_dir": str(frame_root), "sentence": "person near the bench"},
            {"key": "mevis/vid1/1", "dataset": "mevis", "video": "vid1", "exp_id": "1", "frame_dir": str(frame_root), "sentence": "dog beside the bench"},
            {"key": "mevis/vid1/2", "dataset": "mevis", "video": "vid1", "exp_id": "2", "frame_dir": str(frame_root), "sentence": "runner near the bench"},
        ],
    )

    service = WebRunIndexService(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=3600)
    snapshot = service.refresh()

    assert len(snapshot.samples) == 3
    assert snapshot.samples[0].sample_key == "mevis/vid1/0"
    assert snapshot.samples[0].sample_order == 0
    assert snapshot.samples[0].has_metrics is True
    assert snapshot.samples[0].has_failure is False
    assert snapshot.samples[2].sample_key == "mevis/vid1/2"
    assert snapshot.samples[2].has_metrics is False
    assert snapshot.samples[2].has_failure is True


def test_index_service_rebuilds_when_cached_snapshot_lacks_failure_index(tmp_path: Path, monkeypatch) -> None:
    output_root = tmp_path / "runs"
    cache_root = tmp_path / "cache"
    run_dir = output_root / "paper/mevis_v1_main" / "repair_retry_0426"
    _build_run(
        run_dir,
        summary={
            "count": 3,
            "execution_count": 3,
            "stage": "stage2",
            "stage2_completed": 2,
            "stage2_failed": 1,
            "metrics_count": 2,
            "missing_gt": 0,
        },
        selected=["mevis/vid1/0", "mevis/vid1/1", "mevis/vid1/2"],
        metrics={
            "mevis/vid1/0": {"J": 0.2, "F": 0.3, "J&F": 0.25},
            "mevis/vid1/1": {"J": 0.3, "F": 0.4, "J&F": 0.35},
        },
        skips={"mevis/vid1/2": "stage2_failed:ValueError:mask invalid"},
        log_entries=[
            {"ts": "2026-04-29T06:01:01+00:00", "event": "sample_failed", "stage": "stage2", "key": "mevis/vid1/2", "error_type": "ValueError", "error_message": "mask invalid"},
        ],
    )

    service = WebRunIndexService(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=3600)
    fresh = service.refresh()
    payload = fresh.to_dict()
    payload.pop("failures", None)
    service.cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    rebuilt = WebRunIndexService(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=3600)
    calls = {"count": 0}
    original = rebuilt._build_snapshot

    def wrapped():
        calls["count"] += 1
        return original()

    monkeypatch.setattr(rebuilt, "_build_snapshot", wrapped)
    snapshot = rebuilt.initialize()

    assert calls["count"] == 1
    assert len(snapshot.failures) == 1


def test_index_service_rebuilds_when_cached_snapshot_lacks_sample_index(tmp_path: Path, monkeypatch) -> None:
    output_root = tmp_path / "runs"
    cache_root = tmp_path / "cache"
    frame_root = tmp_path / "frames" / "mevis" / "vid1"
    frame_root.mkdir(parents=True, exist_ok=True)
    run_dir = output_root / "paper/mevis_v1_main" / "stage2_eval_0428"
    _build_run(
        run_dir,
        summary={
            "count": 1,
            "execution_count": 1,
            "stage": "stage2",
            "stage2_completed": 1,
            "stage2_failed": 0,
            "metrics_count": 1,
            "missing_gt": 0,
        },
        selected=["mevis/vid1/0"],
        metrics={"mevis/vid1/0": {"J": 0.2, "F": 0.3, "J&F": 0.25}},
        log_entries=[
            {"ts": "2026-04-29T06:01:01+00:00", "event": "sample_completed", "stage": "stage2", "key": "mevis/vid1/0"},
        ],
        samples=[
            {"key": "mevis/vid1/0", "dataset": "mevis", "video": "vid1", "exp_id": "0", "frame_dir": str(frame_root), "sentence": "person near the bench"},
        ],
    )

    service = WebRunIndexService(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=3600)
    fresh = service.refresh()
    payload = fresh.to_dict()
    payload.pop("samples", None)
    service.cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    rebuilt = WebRunIndexService(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=3600)
    calls = {"count": 0}
    original = rebuilt._build_snapshot

    def wrapped():
        calls["count"] += 1
        return original()

    monkeypatch.setattr(rebuilt, "_build_snapshot", wrapped)
    snapshot = rebuilt.initialize()

    assert calls["count"] == 1
    assert len(snapshot.samples) == 1


def test_index_service_defaults_to_mainline_output_root_when_env_missing(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("COAST_OUTPUT_ROOT", raising=False)

    service = WebRunIndexService.from_environment(cache_root=tmp_path / "cache", refresh_interval_seconds=0)

    assert service.output_root == DEFAULT_OUTPUT_ROOT


def test_build_runs_page_context_filters_by_time_range_without_discarding_other_runs() -> None:
    now_ts = datetime.now(timezone.utc).timestamp()
    runs = [
        RunSummaryView(
            status_key="complete",
            status_label="已完成",
            experiment="paper/mevis_v1_main",
            run_id="recent_run",
            stage="stage2",
            backend="sa2va",
            scoring_mode="qframe",
            j_score=0.6,
            f_score=0.7,
            jf_score=0.65,
            completed_count=10,
            selected_count=10,
            metrics_count=10,
            updated_at_ts=now_ts - 60,
            updated_at="recent",
            issues=[],
        ),
        RunSummaryView(
            status_key="issue",
            status_label="异常/有问题",
            experiment="paper/mevis_v1_main",
            run_id="old_run",
            stage="stage2",
            backend="sa2va",
            scoring_mode="qframe",
            j_score=0.2,
            f_score=0.3,
            jf_score=0.25,
            completed_count=5,
            selected_count=10,
            metrics_count=5,
            updated_at_ts=now_ts - (72 * 60 * 60 + 60),
            updated_at="old",
            issues=["metrics mismatch"],
        ),
    ]

    context = build_runs_page_context(runs=runs, last_indexed_at="Indexed 2 runs", time_range="24h")

    assert [run.run_id for run in context.runs] == ["recent_run"]
    assert context.page_state == "default"
    assert context.selected_run is not None
    assert context.selected_run.run_id == "recent_run"
    assert context.page_title == "运行"
    assert context.nav_items[0].label == "运行"
