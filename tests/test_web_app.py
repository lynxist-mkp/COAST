from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from coast.cli import build_parser, cmd_web
from coast.web.app import create_app


def _read_csv_rows(content: bytes) -> list[dict[str, str]]:
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
    return list(reader)


def _write_metrics_jsonl(run_dir: Path, metrics: dict[str, dict[str, float]]) -> None:
    metrics_path = run_dir / "metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for key, metric in metrics.items():
        lines.append(
            json.dumps(
                {
                    "sample_key": key,
                    "dataset": metric.get("dataset", "mevis"),
                    "video": metric.get("video", key.split("/")[1] if "/" in key else "vid"),
                    "exp_id": metric.get("exp_id", key.split("/")[-1]),
                    "J": metric["J"],
                    "F": metric["F"],
                    "J&F": metric["J&F"],
                    "mask_path": metric.get("mask_path", f"artifacts/{key.replace('/', '_')}.npy"),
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


def _write_stage1_artifact(
    run_dir: Path,
    *,
    sample_key: str,
    clauses: list[str],
    frame_indices: list[int],
    selected_clip_indices: list[int],
    candidate_windows: list[list[int]],
) -> None:
    artifact_path = run_dir / "artifacts" / "stage1" / f"{sample_key.replace('/', '__')}.json"
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(
        json.dumps(
            {
                "sample_key": sample_key,
                "clauses": clauses,
                "frame_indices": frame_indices,
                "selected_clip_indices": selected_clip_indices,
                "candidate_windows": candidate_windows,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


def _write_frame_sequence(frame_dir: Path, *, frame_count: int) -> None:
    frame_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(frame_count):
        Image.new("RGB", (6, 4), color=(40 + idx * 10, 60, 80 + idx * 5)).save(frame_dir / f"{idx:05d}.jpg")


def _write_mask_artifact(run_dir: Path, *, mask_path: str, frame_count: int) -> None:
    artifact_path = run_dir / mask_path
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    masks = np.zeros((frame_count, 4, 6), dtype=np.uint8)
    for idx in range(frame_count):
        masks[idx, 1:3, min(idx, 4) : min(idx, 4) + 2] = 1
    np.save(artifact_path, masks)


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


def _build_sample_app(tmp_path: Path, *, with_runs: bool = True):
    output_root = tmp_path / "runs"
    cache_root = tmp_path / "cache"
    if with_runs:
        frame_root = tmp_path / "frames" / "mevis" / "vid1"
        _write_frame_sequence(frame_root, frame_count=4)
        _build_run(
            output_root / "paper/mevis_v1_main" / "stage2_eval_0428",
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
                "mevis/vid1/0": {
                    "J": 0.2,
                    "F": 0.4,
                    "J&F": 0.3,
                    "mask_path": "artifacts/stage2/mevis__vid1__0/full_masks.npy",
                },
                "mevis/vid1/1": {
                    "J": 0.4,
                    "F": 0.6,
                    "J&F": 0.5,
                    "mask_path": "artifacts/stage2/mevis__vid1__1/full_masks.npy",
                },
            },
            log_entries=[
                {"ts": "2026-04-29T06:00:00+00:00", "event": "run_start", "stage": "stage2"},
                {"ts": "2026-04-29T06:00:01+00:00", "event": "stage_start", "stage": "stage2", "sample_count": 2},
                {"ts": "2026-04-29T06:00:02+00:00", "event": "sample_completed", "stage": "stage2", "key": "mevis/vid1/0"},
                {"ts": "2026-04-29T06:00:03+00:00", "event": "sample_completed", "stage": "stage2", "key": "mevis/vid1/1"},
                {"ts": "2026-04-29T06:00:04+00:00", "event": "stage_end", "stage": "stage2", "completed": 2, "failed": 0, "missing_gt": 0},
            ],
            samples=[
                {
                    "key": "mevis/vid1/0",
                    "dataset": "mevis",
                    "video": "vid1",
                    "exp_id": "0",
                    "frame_dir": str(frame_root),
                    "sentence": "person near the bench",
                },
                {
                    "key": "mevis/vid1/1",
                    "dataset": "mevis",
                    "video": "vid1",
                    "exp_id": "1",
                    "frame_dir": str(frame_root),
                    "sentence": "dog beside the bench",
                },
            ],
        )
        _write_stage1_artifact(
            output_root / "paper/mevis_v1_main" / "stage2_eval_0428",
            sample_key="mevis/vid1/0",
            clauses=["person", "near the bench"],
            frame_indices=[0, 1, 2, 3],
            selected_clip_indices=[1, 2],
            candidate_windows=[[0, 1], [2, 3]],
        )
        _write_stage1_artifact(
            output_root / "paper/mevis_v1_main" / "stage2_eval_0428",
            sample_key="mevis/vid1/1",
            clauses=["dog", "beside the bench"],
            frame_indices=[0, 1, 2, 3],
            selected_clip_indices=[0, 3],
            candidate_windows=[[0, 1, 2], [1, 2, 3]],
        )
        _write_mask_artifact(
            output_root / "paper/mevis_v1_main" / "stage2_eval_0428",
            mask_path="artifacts/stage2/mevis__vid1__0/full_masks.npy",
            frame_count=4,
        )
        _write_mask_artifact(
            output_root / "paper/mevis_v1_main" / "stage2_eval_0428",
            mask_path="artifacts/stage2/mevis__vid1__1/full_masks.npy",
            frame_count=4,
        )
        _build_run(
            output_root / "paper/mevis_v1_main" / "stage2_live_0429",
            summary={
                "count": 2,
                "execution_count": 2,
                "stage": "stage2",
                "stage2_completed": 1,
                "stage2_failed": 0,
                "metrics_count": 1,
                "missing_gt": 0,
                "J": 0.1,
                "F": 0.2,
                "J&F": 0.15,
            },
            selected=["mevis/vid1/0", "mevis/vid1/1"],
            metrics={
                "mevis/vid1/0": {"J": 0.1, "F": 0.2, "J&F": 0.15},
            },
            log_entries=[
                {"ts": "2026-04-29T06:00:00+00:00", "event": "run_start", "stage": "stage2"},
                {"ts": "2026-04-29T06:00:01+00:00", "event": "stage_start", "stage": "stage2", "sample_count": 2},
                {"ts": "2026-04-29T06:00:02+00:00", "event": "sample_completed", "stage": "stage2", "key": "mevis/vid1/0"},
            ],
            samples=[
                {
                    "key": "mevis/vid1/0",
                    "dataset": "mevis",
                    "video": "vid1",
                    "exp_id": "0",
                    "frame_dir": str(frame_root),
                    "sentence": "cat near the bench",
                },
                {
                    "key": "mevis/vid1/1",
                    "dataset": "mevis",
                    "video": "vid1",
                    "exp_id": "1",
                    "frame_dir": str(frame_root),
                    "sentence": "bird on the bench",
                },
            ],
        )
        _build_run(
            output_root / "paper/mevis_v1_main" / "window_gap4_0427",
            summary={
                "count": 2,
                "execution_count": 2,
                "stage": "stage2",
                "stage2_completed": 0,
                "stage2_failed": 0,
                "metrics_count": 0,
                "missing_gt": 0,
            },
            selected=["mevis/vid1/0", "mevis/vid1/1"],
            metrics={},
            log_entries=[
                {"ts": "2026-04-29T05:00:00+00:00", "event": "run_start", "stage": "stage2"},
                {"ts": "2026-04-29T05:00:01+00:00", "event": "stage_start", "stage": "stage2", "sample_count": 2},
            ],
            samples=[
                {
                    "key": "mevis/vid1/0",
                    "dataset": "mevis",
                    "video": "vid1",
                    "exp_id": "0",
                    "frame_dir": str(frame_root),
                    "sentence": "window candidate zero",
                },
                {
                    "key": "mevis/vid1/1",
                    "dataset": "mevis",
                    "video": "vid1",
                    "exp_id": "1",
                    "frame_dir": str(frame_root),
                    "sentence": "window candidate one",
                },
            ],
        )
        _build_run(
            output_root / "paper/mevis_v1_main" / "repair_retry_0426",
            summary={
                "count": 3,
                "execution_count": 3,
                "stage": "stage2",
                "stage2_completed": 2,
                "stage2_failed": 1,
                "metrics_count": 2,
                "missing_gt": 0,
                "cache_hits": 5,
                "cache_misses": 0,
                "qframe_cached": 1,
                "stage1_cached": 0,
                "clip_mask_cached": 0,
                "full_mask_cached": 0,
                "metrics_cached": 0,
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
            samples=[
                {
                    "key": "mevis/vid1/0",
                    "dataset": "mevis",
                    "video": "vid1",
                    "exp_id": "0",
                    "frame_dir": str(frame_root),
                    "sentence": "repair candidate zero",
                },
                {
                    "key": "mevis/vid1/1",
                    "dataset": "mevis",
                    "video": "vid1",
                    "exp_id": "1",
                    "frame_dir": str(frame_root),
                    "sentence": "repair candidate one",
                },
                {
                    "key": "mevis/vid1/2",
                    "dataset": "mevis",
                    "video": "vid1",
                    "exp_id": "2",
                    "frame_dir": str(frame_root),
                    "sentence": "repair candidate two",
                },
            ],
        )
    return output_root, cache_root


def test_create_app_serves_runs_index(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/")

    assert response.status_code == 200
    assert "COAST Web" in response.text
    assert "运行" in response.text
    assert "运行详情" in response.text
    assert "对比" in response.text
    assert "失败" in response.text
    assert "审查列表" in response.text
    assert "样例审查" in response.text
    assert 'lang="zh-CN"' in response.text
    assert "中文" in response.text
    assert "English" in response.text


def test_runs_index_can_render_english_locale(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/runs?lang=en")

    assert response.status_code == 200
    assert "Runs" in response.text
    assert "Run Detail" in response.text
    assert "Filter runs" in response.text
    assert "Selected run" in response.text
    assert 'lang="en"' in response.text


def test_runs_index_contains_table_filters_and_summary_panel(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/runs")

    assert response.status_code == 200
    assert "筛选运行" in response.text
    assert "状态" in response.text
    assert "实验" in response.text
    assert "运行 ID" in response.text
    assert "J&amp;F" in response.text
    assert "已选择运行" in response.text
    assert "索引状态" in response.text
    assert "语言切换" in response.text
    assert "stage2_eval_0428" in response.text
    assert "stage2_live_0429" in response.text
    assert "paper/mevis_v1_main/stage2_eval_0428" in response.text


def test_runs_index_maps_all_run_statuses_to_css_classes(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/runs")

    assert response.status_code == 200
    assert "status-running" in response.text
    assert "status-complete" in response.text
    assert "status-incomplete" in response.text
    assert "status-issue" in response.text


def test_runs_index_renders_no_results_state(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/runs?status=archived")

    assert response.status_code == 200
    assert "没有运行符合当前筛选条件。" in response.text
    assert "清除筛选" in response.text


def test_runs_index_renders_empty_state(tmp_path: Path) -> None:
    output_root = tmp_path / "runs"
    cache_root = tmp_path / "cache"
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/runs?scenario=empty")

    assert response.status_code == 200
    assert "暂无已索引运行。" in response.text
    assert "配置索引器" in response.text


def test_run_detail_renders_summary_and_failure_sections(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/runs/paper/mevis_v1_main/repair_retry_0426")

    assert response.status_code == 200
    assert "运行详情" in response.text
    assert "失败摘要" in response.text
    assert "事件摘要" in response.text
    assert "样本失败" in response.text
    assert "mask invalid" in response.text
    assert "返回运行列表" in response.text
    assert "/failures?run_path=paper%2Fmevis_v1_main%2Frepair_retry_0426&amp;lang=zh" in response.text
    assert "/sample-review?run_path=paper%2Fmevis_v1_main%2Frepair_retry_0426&amp;sample_key=mevis%2Fvid1%2F2&amp;lang=zh" in response.text


def test_run_detail_exposes_csv_export_link_and_download(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    detail_response = client.get("/runs/paper/mevis_v1_main/repair_retry_0426")
    export_response = client.get("/runs/paper/mevis_v1_main/repair_retry_0426/export?format=csv")

    assert detail_response.status_code == 200
    assert "/runs/paper/mevis_v1_main/repair_retry_0426/export?format=csv&amp;lang=zh" in detail_response.text
    assert export_response.status_code == 200
    assert export_response.headers["content-type"].startswith("text/csv")
    assert "attachment; filename=" in export_response.headers["content-disposition"]
    rows = _read_csv_rows(export_response.content)
    assert len(rows) == 1
    assert rows[0]["run_id"] == "repair_retry_0426"
    assert rows[0]["stage2_failures"] == "1"
    assert rows[0]["sample_failed"] == "1"


def test_run_export_rejects_non_csv_format(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/runs/paper/mevis_v1_main/stage2_eval_0428/export?format=json")

    assert response.status_code == 400


def test_run_detail_can_render_english_locale(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/runs/paper/mevis_v1_main/stage2_eval_0428?lang=en")

    assert response.status_code == 200
    assert "Run Detail" in response.text
    assert "Failure summary" in response.text
    assert "Event summary" in response.text
    assert "Failures" in response.text
    assert "Back to runs" in response.text


def test_run_detail_returns_404_for_unknown_run(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/runs/paper/mevis_v1_main/missing_run")

    assert response.status_code == 404


def test_failures_page_renders_global_summary_and_records(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/failures")

    assert response.status_code == 200
    assert "失败" in response.text
    assert "失败记录" in response.text
    assert "repair_retry_0426" in response.text
    assert "mevis/vid1/2" in response.text
    assert "ValueError" in response.text
    assert "mask invalid" in response.text
    assert "查看运行详情" in response.text
    assert "打开样例审查" in response.text


def test_failures_page_exposes_export_link_and_downloads_filtered_csv(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    page_response = client.get("/failures?run_path=paper/mevis_v1_main/repair_retry_0426&stage=stage2&error_type=ValueError")
    export_response = client.get(
        "/failures/export?run_path=paper/mevis_v1_main/repair_retry_0426&stage=stage2&error_type=ValueError&format=csv"
    )

    assert page_response.status_code == 200
    assert "/failures/export?run_path=paper%2Fmevis_v1_main%2Frepair_retry_0426&amp;stage=stage2&amp;failure_kind=&amp;reason=&amp;error_type=ValueError&amp;format=csv&amp;lang=zh" in page_response.text
    assert export_response.status_code == 200
    assert export_response.headers["content-type"].startswith("text/csv")
    rows = _read_csv_rows(export_response.content)
    assert len(rows) == 1
    assert rows[0]["run_id"] == "repair_retry_0426"
    assert rows[0]["sample_key"] == "mevis/vid1/2"
    assert rows[0]["stage"] == "stage2"
    assert rows[0]["failure_kind"] == "sample_failed"
    assert rows[0]["error_type"] == "ValueError"


def test_failures_export_rejects_non_csv_format(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/failures/export?format=json")

    assert response.status_code == 400
    assert "Only csv export is supported." in response.text


def test_failures_page_can_render_english_locale(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/failures?lang=en")

    assert response.status_code == 200
    assert "Failures" in response.text
    assert "Failure records" in response.text
    assert "View run detail" in response.text


def test_failures_page_filters_by_run_path_and_stage(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/failures?run_path=paper/mevis_v1_main/repair_retry_0426&stage=stage2")

    assert response.status_code == 200
    assert "repair_retry_0426" in response.text
    assert "mevis/vid1/2" in response.text
    assert response.text.count("查看运行详情") == 1


def test_failures_page_renders_empty_state_when_no_failures_exist(tmp_path: Path) -> None:
    output_root = tmp_path / "runs"
    cache_root = tmp_path / "cache"
    _build_run(
        output_root / "paper/mevis_v1_main" / "stage2_eval_0428",
        summary={
            "count": 2,
            "execution_count": 2,
            "stage": "stage2",
            "stage2_completed": 2,
            "stage2_failed": 0,
            "metrics_count": 2,
            "missing_gt": 0,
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
            {"ts": "2026-04-29T06:00:01+00:00", "event": "stage_end", "stage": "stage2", "completed": 2, "failed": 0, "missing_gt": 0},
        ],
    )
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/failures")

    assert response.status_code == 200
    assert "暂无失败记录。" in response.text


def test_failures_export_returns_header_only_when_no_failures_exist(tmp_path: Path) -> None:
    output_root = tmp_path / "runs"
    cache_root = tmp_path / "cache"
    _build_run(
        output_root / "paper/mevis_v1_main" / "stage2_eval_0428",
        summary={
            "count": 2,
            "execution_count": 2,
            "stage": "stage2",
            "stage2_completed": 2,
            "stage2_failed": 0,
            "metrics_count": 2,
            "missing_gt": 0,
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
            {"ts": "2026-04-29T06:00:01+00:00", "event": "stage_end", "stage": "stage2", "completed": 2, "failed": 0, "missing_gt": 0},
        ],
    )
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/failures/export?format=csv")

    assert response.status_code == 200
    rows = _read_csv_rows(response.content)
    assert rows == []


def test_failures_page_renders_no_results_state_when_filters_exclude_all_records(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/failures?error_type=RuntimeError")

    assert response.status_code == 200
    assert "没有失败记录符合当前筛选条件。" in response.text


def test_failures_export_returns_header_only_when_filters_match_nothing(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/failures/export?error_type=RuntimeError&format=csv")

    assert response.status_code == 200
    rows = _read_csv_rows(response.content)
    assert rows == []


def test_compare_page_prompts_for_two_runs_by_default(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/compare")

    assert response.status_code == 200
    assert "对比" in response.text
    assert "至少选择 2 个运行后才会显示正式对比结果。" in response.text
    assert "导出摘要" in response.text
    assert "aria-disabled=\"true\"" in response.text


def test_compare_page_can_render_english_locale(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/compare?lang=en")

    assert response.status_code == 200
    assert "Compare" in response.text
    assert "Select at least 2 runs to render a comparison." in response.text


def test_compare_page_renders_diff_table_for_two_runs(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get(
        "/compare?run_path=paper/mevis_v1_main/stage2_eval_0428&run_path=paper/mevis_v1_main/repair_retry_0426"
    )

    assert response.status_code == 200
    assert "stage2_eval_0428" in response.text
    assert "repair_retry_0426" in response.text
    assert "J&amp;F" in response.text
    assert "metrics_count" in response.text
    assert "cache_hits" in response.text
    assert "sample_repair_failed" in response.text
    assert "/compare/export?run_path=paper%2Fmevis_v1_main%2Fstage2_eval_0428&amp;run_path=paper%2Fmevis_v1_main%2Frepair_retry_0426&amp;format=csv&amp;lang=zh" in response.text


def test_compare_export_requires_two_runs_and_returns_csv(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    invalid = client.get("/compare/export?run_path=paper/mevis_v1_main/stage2_eval_0428&format=csv")
    valid = client.get(
        "/compare/export?run_path=paper/mevis_v1_main/stage2_eval_0428&run_path=paper/mevis_v1_main/repair_retry_0426&format=csv"
    )

    assert invalid.status_code == 400
    assert valid.status_code == 200
    assert valid.headers["content-type"].startswith("text/csv")
    rows = _read_csv_rows(valid.content)
    assert rows[0]["field"] == "J"
    assert rows[0]["differs"] == "true"
    assert rows[0]["paper/mevis_v1_main/stage2_eval_0428"] == "0.300"
    assert rows[0]["paper/mevis_v1_main/repair_retry_0426"] == "0.200"


def test_compare_export_rejects_non_csv_format(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get(
        "/compare/export?run_path=paper/mevis_v1_main/stage2_eval_0428&run_path=paper/mevis_v1_main/repair_retry_0426&format=json"
    )

    assert response.status_code == 400


def test_compare_page_warns_when_selected_runs_are_not_directly_comparable(tmp_path: Path) -> None:
    output_root = tmp_path / "runs"
    cache_root = tmp_path / "cache"
    _build_run(
        output_root / "paper/mevis_v1_main" / "stage1_smoke_0428",
        summary={
            "count": 1,
            "execution_count": 1,
            "stage": "stage1",
            "stage1_completed": 1,
            "metrics_count": 0,
            "missing_gt": 0,
            "scoring_mode": "qframe",
        },
        selected=["mevis/vid1/0"],
        metrics={},
        log_entries=[
            {"ts": "2026-04-29T04:00:00+00:00", "event": "run_start", "stage": "stage1"},
            {"ts": "2026-04-29T04:00:01+00:00", "event": "stage_end", "stage": "stage1", "completed": 1, "failed": 0, "missing_gt": 0},
        ],
    )
    _build_run(
        output_root / "paper/mevis_v1_main" / "stage2_eval_0428",
        summary={
            "count": 1,
            "execution_count": 1,
            "stage": "stage2",
            "stage2_completed": 1,
            "metrics_count": 1,
            "missing_gt": 0,
            "stage2_backend": "sa2va",
            "scoring_mode": "qframe",
            "J": 0.2,
            "F": 0.4,
            "J&F": 0.3,
        },
        selected=["mevis/vid1/0"],
        metrics={"mevis/vid1/0": {"J": 0.2, "F": 0.4, "J&F": 0.3}},
        log_entries=[
            {"ts": "2026-04-29T05:00:00+00:00", "event": "run_start", "stage": "stage2"},
            {"ts": "2026-04-29T05:00:01+00:00", "event": "stage_end", "stage": "stage2", "completed": 1, "failed": 0, "missing_gt": 0},
        ],
    )
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get(
        "/compare?run_path=paper/mevis_v1_main/stage1_smoke_0428&run_path=paper/mevis_v1_main/stage2_eval_0428"
    )

    assert response.status_code == 200
    assert "这些运行的 stage、backend 或 scoring mode 不一致，仅供参考比较。" in response.text


def test_sample_review_prompts_for_selection_by_default(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/sample-review")

    assert response.status_code == 200
    assert "样例审查" in response.text
    assert "选择一个运行和样例以开始审查。" in response.text


def test_sample_review_can_render_english_locale(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/sample-review?lang=en")

    assert response.status_code == 200
    assert "Sample Review" in response.text
    assert "Select a run and sample to start reviewing." in response.text


def test_sample_review_renders_sample_metadata_metrics_and_review_form(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/sample-review?run_path=paper/mevis_v1_main/stage2_eval_0428&sample_key=mevis/vid1/0&frame=2")

    assert response.status_code == 200
    assert "person near the bench" in response.text
    assert "候选窗口" in response.text
    assert "selected_clip_indices" in response.text
    assert "review_status" in response.text
    assert "queued_for_review" in response.text
    assert "00002" in response.text


def test_sample_review_supports_previous_and_next_navigation(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/sample-review?run_path=paper/mevis_v1_main/stage2_eval_0428&sample_key=mevis/vid1/1")

    assert response.status_code == 200
    assert "/sample-review?run_path=paper%2Fmevis_v1_main%2Fstage2_eval_0428&amp;sample_key=mevis%2Fvid1%2F0&amp;lang=zh" in response.text
    assert "上一个样例" in response.text
    assert "下一个样例" not in response.text


def test_sample_review_preview_endpoints_return_images(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    frame_response = client.get(
        "/sample-review/frame?run_path=paper/mevis_v1_main/stage2_eval_0428&sample_key=mevis/vid1/0&frame=1"
    )
    overlay_response = client.get(
        "/sample-review/mask-overlay?run_path=paper/mevis_v1_main/stage2_eval_0428&sample_key=mevis/vid1/0&frame=1"
    )

    assert frame_response.status_code == 200
    assert frame_response.headers["content-type"] == "image/jpeg"
    assert overlay_response.status_code == 200
    assert overlay_response.headers["content-type"] == "image/png"


def test_sample_review_preview_endpoint_rejects_out_of_range_frame(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get(
        "/sample-review/mask-overlay?run_path=paper/mevis_v1_main/stage2_eval_0428&sample_key=mevis/vid1/0&frame=9"
    )

    assert response.status_code == 404
    assert response.json()["detail"]


def test_sample_review_returns_404_for_unknown_sample(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/sample-review?run_path=paper/mevis_v1_main/stage2_eval_0428&sample_key=mevis/vid1/404")

    assert response.status_code == 404


def test_sample_review_can_persist_review_data(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.post(
        "/sample-review/review",
        data={
            "run_path": "paper/mevis_v1_main/stage2_eval_0428",
            "sample_key": "mevis/vid1/0",
            "lang": "zh",
            "review_status": "已审查",
            "tags": "mask,good",
            "note": "looks stable",
            "bookmarked": "on",
            "queued_for_review": "on",
        },
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert "looks stable" in response.text
    assert 'option value="已审查" selected' in response.text


def test_reviews_page_renders_all_samples_when_queue_is_empty(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/reviews")

    assert response.status_code == 200
    assert "审查列表" in response.text
    assert "当前没有复查队列，已回退为全部样例视图。" in response.text
    assert "person near the bench" in response.text
    assert "repair candidate two" in response.text
    assert "打开样例审查" in response.text
    assert 'action="/reviews/quick-update"' in response.text
    assert 'name="review_status"' in response.text
    assert 'name="bookmarked"' in response.text
    assert 'name="queued_for_review"' in response.text


def test_reviews_page_defaults_to_queue_when_review_queue_exists(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))
    client.app.state.review_store.upsert(
        run_path="paper/mevis_v1_main/repair_retry_0426",
        sample_key="mevis/vid1/2",
        review_status="待复查",
        tags=["urgent"],
        note="queue first",
        bookmarked=False,
        queued_for_review=True,
    )

    response = client.get("/reviews")

    assert response.status_code == 200
    assert "当前默认视图：复查队列。" in response.text
    assert "repair candidate two" in response.text
    assert "person near the bench" not in response.text


def test_reviews_page_can_render_english_locale(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/reviews?lang=en")

    assert response.status_code == 200
    assert "Reviews" in response.text
    assert "No queued samples were found, so this view falls back to all indexed samples." in response.text


def test_reviews_page_supports_filters_and_query_search(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))
    client.app.state.review_store.upsert(
        run_path="paper/mevis_v1_main/stage2_eval_0428",
        sample_key="mevis/vid1/0",
        review_status="已审查",
        tags=["alpha", "focus"],
        note="done",
        bookmarked=True,
        queued_for_review=False,
    )

    response = client.get(
        "/reviews?run_path=paper/mevis_v1_main/stage2_eval_0428&review_status=已审查&bookmarked=true&tag=focus&q=person"
    )

    assert response.status_code == 200
    assert "person near the bench" in response.text
    assert "dog beside the bench" not in response.text
    assert "repair candidate two" not in response.text


def test_reviews_quick_update_preserves_tags_note_and_redirect_filters(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))
    client.app.state.review_store.upsert(
        run_path="paper/mevis_v1_main/stage2_eval_0428",
        sample_key="mevis/vid1/0",
        review_status="待审查",
        tags=["alpha", "focus"],
        note="keep me",
        bookmarked=False,
        queued_for_review=False,
    )

    response = client.post(
        "/reviews/quick-update",
        data={
            "run_path": "paper/mevis_v1_main/stage2_eval_0428",
            "sample_key": "mevis/vid1/0",
            "review_status": "已审查",
            "bookmarked": "on",
            "lang": "zh",
            "run_path_filter": "paper/mevis_v1_main/stage2_eval_0428",
            "review_status_filter": "待审查",
            "queued_for_review_filter": "",
            "bookmarked_filter": "",
            "tag_filter": "focus",
            "q_filter": "person",
            "page": "2",
            "page_size": "20",
        },
        follow_redirects=False,
    )

    assert response.status_code == 303
    assert response.headers["location"] == (
        "/reviews?run_path=paper%2Fmevis_v1_main%2Fstage2_eval_0428&review_status=%E5%BE%85%E5%AE%A1%E6%9F%A5"
        "&queued_for_review=&bookmarked=&tag=focus&q=person&page=2&page_size=20&lang=zh"
    )
    record = client.app.state.review_store.get("paper/mevis_v1_main/stage2_eval_0428", "mevis/vid1/0")
    assert record.review_status == "已审查"
    assert record.bookmarked is True
    assert record.queued_for_review is False
    assert record.tags == ["alpha", "focus"]
    assert record.note == "keep me"


def test_reviews_quick_update_removes_record_from_queue_view_when_unqueued(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))
    client.app.state.review_store.upsert(
        run_path="paper/mevis_v1_main/repair_retry_0426",
        sample_key="mevis/vid1/2",
        review_status="待复查",
        tags=["urgent"],
        note="queue first",
        bookmarked=False,
        queued_for_review=True,
    )

    response = client.post(
        "/reviews/quick-update",
        data={
            "run_path": "paper/mevis_v1_main/repair_retry_0426",
            "sample_key": "mevis/vid1/2",
            "review_status": "待复查",
            "lang": "zh",
            "run_path_filter": "",
            "review_status_filter": "",
            "queued_for_review_filter": "true",
            "bookmarked_filter": "",
            "tag_filter": "",
            "q_filter": "",
            "page": "1",
            "page_size": "50",
        },
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert "repair candidate two" not in response.text
    assert "没有样例符合当前筛选条件。" in response.text


def test_reviews_quick_update_removes_record_from_status_view_when_status_changes(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))
    client.app.state.review_store.upsert(
        run_path="paper/mevis_v1_main/repair_retry_0426",
        sample_key="mevis/vid1/2",
        review_status="待复查",
        tags=["urgent"],
        note="status filter",
        bookmarked=False,
        queued_for_review=True,
    )

    response = client.post(
        "/reviews/quick-update",
        data={
            "run_path": "paper/mevis_v1_main/repair_retry_0426",
            "sample_key": "mevis/vid1/2",
            "review_status": "已审查",
            "queued_for_review": "on",
            "lang": "zh",
            "run_path_filter": "",
            "review_status_filter": "待复查",
            "queued_for_review_filter": "",
            "bookmarked_filter": "",
            "tag_filter": "",
            "q_filter": "",
            "page": "1",
            "page_size": "50",
        },
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert "repair candidate two" not in response.text
    assert "没有样例符合当前筛选条件。" in response.text


def test_reviews_page_exposes_export_link_and_downloads_all_filtered_rows(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))
    client.app.state.review_store.upsert(
        run_path="paper/mevis_v1_main/stage2_eval_0428",
        sample_key="mevis/vid1/0",
        review_status="已审查",
        tags=["alpha", "focus"],
        note="done",
        bookmarked=True,
        queued_for_review=False,
    )

    page_response = client.get(
        "/reviews?run_path=paper/mevis_v1_main/stage2_eval_0428&review_status=已审查&bookmarked=true&tag=focus&q=person&page=2&page_size=2"
    )
    export_response = client.get(
        "/reviews/export?run_path=paper/mevis_v1_main/stage2_eval_0428&review_status=已审查&bookmarked=true&tag=focus&q=person&page=2&page_size=2&format=csv"
    )

    assert page_response.status_code == 200
    assert "/reviews/export?run_path=paper%2Fmevis_v1_main%2Fstage2_eval_0428&amp;review_status=%E5%B7%B2%E5%AE%A1%E6%9F%A5&amp;queued_for_review=&amp;bookmarked=true&amp;tag=focus&amp;q=person&amp;format=csv&amp;lang=zh" in page_response.text
    assert export_response.status_code == 200
    assert export_response.headers["content-type"].startswith("text/csv")
    rows = _read_csv_rows(export_response.content)
    assert len(rows) == 1
    assert rows[0]["sample_key"] == "mevis/vid1/0"
    assert rows[0]["tags"] == "alpha; focus"
    assert rows[0]["bookmarked"] == "true"


def test_reviews_export_uses_default_review_values_and_ignores_pagination(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/reviews/export?run_path=paper/mevis_v1_main/stage2_eval_0428&page=2&page_size=1&format=csv")

    assert response.status_code == 200
    rows = _read_csv_rows(response.content)
    assert len(rows) == 2
    assert {row["sample_key"] for row in rows} == {"mevis/vid1/0", "mevis/vid1/1"}
    assert all(row["review_status"] == "待审查" for row in rows)
    assert all(row["bookmarked"] == "false" for row in rows)


def test_reviews_export_rejects_non_csv_format(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/reviews/export?format=json")

    assert response.status_code == 400


def test_reviews_page_supports_pagination(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/reviews?page=2&page_size=2")

    assert response.status_code == 200
    assert "第 2 页 / 共 9 个样例" in response.text
    assert response.text.count("打开样例审查") == 2


def test_reviews_page_renders_empty_state_when_no_samples_exist(tmp_path: Path) -> None:
    output_root = tmp_path / "runs"
    cache_root = tmp_path / "cache"
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/reviews")

    assert response.status_code == 200
    assert "暂无可审查样例。" in response.text


def test_reviews_page_renders_no_results_state_when_filters_exclude_all_samples(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/reviews?q=not-found&review_status=已审查")

    assert response.status_code == 200
    assert "没有样例符合当前筛选条件。" in response.text


def test_cli_parser_accepts_web_subcommand() -> None:
    parser = build_parser()

    args = parser.parse_args(["web", "--host", "0.0.0.0", "--port", "9100"])

    assert args.command == "web"
    assert args.host == "0.0.0.0"
    assert args.port == 9100


def test_cli_parser_defaults_web_bind_to_public_host() -> None:
    parser = build_parser()

    args = parser.parse_args(["web"])

    assert args.command == "web"
    assert args.host == "0.0.0.0"
    assert args.port == 8123


def test_cmd_web_starts_uvicorn(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_run(app: str, *, host: str, port: int, reload: bool) -> None:
        captured["app"] = app
        captured["host"] = host
        captured["port"] = port
        captured["reload"] = reload

    monkeypatch.setattr("uvicorn.run", fake_run)
    parser = build_parser()
    args = parser.parse_args(["web", "--host", "127.0.0.1", "--port", "8010", "--reload"])

    result = cmd_web(args)

    assert result == 0
    assert captured == {
        "app": "coast.web.app:app",
        "host": "127.0.0.1",
        "port": 8010,
        "reload": True,
    }
