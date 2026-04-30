from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from coast.cli import build_parser, cmd_web
from coast.web.app import create_app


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


def _build_run(
    run_dir: Path,
    *,
    summary: dict[str, object],
    selected: list[str],
    metrics: dict[str, dict[str, float]],
    skips: dict[str, str] | None = None,
    log_entries: list[dict[str, object]] | None = None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_state(run_dir, selected=selected, metrics=metrics, skips=skips)
    if metrics:
        _write_metrics_jsonl(run_dir, metrics)
    if log_entries:
        _write_run_log(run_dir, log_entries)
    _write_summary(run_dir, summary)


def _build_sample_app(tmp_path: Path, *, with_runs: bool = True):
    output_root = tmp_path / "runs"
    cache_root = tmp_path / "cache"
    if with_runs:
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


def test_failures_page_renders_no_results_state_when_filters_exclude_all_records(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/failures?error_type=RuntimeError")

    assert response.status_code == 200
    assert "没有失败记录符合当前筛选条件。" in response.text


def test_compare_page_prompts_for_two_runs_by_default(tmp_path: Path) -> None:
    output_root, cache_root = _build_sample_app(tmp_path)
    client = TestClient(create_app(output_root=output_root, cache_root=cache_root, refresh_interval_seconds=0))

    response = client.get("/compare")

    assert response.status_code == 200
    assert "对比" in response.text
    assert "至少选择 2 个运行后才会显示正式对比结果。" in response.text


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
