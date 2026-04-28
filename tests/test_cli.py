from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def run_cli(*args: str, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "coast.cli", *args],
        cwd=cwd,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def test_doctor_mock_succeeds(tmp_path: Path, monkeypatch) -> None:
    env = {
        **dict(monkeypatch.context().__enter__()._setitem if False else {}),
        "PYTHONPATH": str(Path.cwd() / "src"),
        "COAST_DATA_ROOT": str(tmp_path / "data"),
        "COAST_MODEL_ROOT": str(tmp_path / "models"),
        "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
    }

    result = run_cli("doctor", "--mock", cwd=Path.cwd(), env=env)

    assert result.returncode == 0
    assert "COAST doctor" in result.stdout
    assert "mock: ok" in result.stdout


def test_doctor_checks_model_registry_paths(tmp_path: Path, monkeypatch) -> None:
    model_root = tmp_path / "models"
    (model_root / "ByteDance" / "Sa2VA-Qwen3-VL-4B").mkdir(parents=True)
    (model_root / "ByteDance" / "Sa2VA-Qwen3-VL-4B" / "config.json").write_text("{}")
    (model_root / "BeichenZhang" / "LongCLIP-L").mkdir(parents=True)
    (model_root / "BeichenZhang" / "LongCLIP-L" / "longclip-L.pt").write_bytes(b"")
    env = {
        "PYTHONPATH": str(Path.cwd() / "src"),
        "COAST_DATA_ROOT": str(tmp_path / "data"),
        "COAST_MODEL_ROOT": str(model_root),
        "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
    }

    result = run_cli("doctor", cwd=Path.cwd(), env=env)

    assert result.returncode == 0
    assert "model: sa2va_qwen3_vl_4b: missing" in result.stdout
    assert "model: longclip_l: ok" in result.stdout


def test_doctor_reports_dataset_and_longclip_repo_status(tmp_path: Path) -> None:
    model_root = tmp_path / "models"
    longclip_root = tmp_path / "Long-CLIP"
    (longclip_root / "model").mkdir(parents=True)
    (longclip_root / "model" / "longclip.py").write_text("")
    env = {
        "PYTHONPATH": str(Path.cwd() / "src"),
        "COAST_DATA_ROOT": str(tmp_path / "data" / "video_datas"),
        "COAST_MODEL_ROOT": str(model_root),
        "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
        "COAST_LONGCLIP_ROOT": str(longclip_root),
    }

    result = run_cli("doctor", cwd=Path.cwd(), env=env)

    assert result.returncode == 0
    assert "COAST_DATA_ROOT: ok" in result.stdout
    assert "normalized=" in result.stdout
    assert "longclip_repo: ok" in result.stdout
    assert "dataset: mevis/valid_u: expressions=missing" in result.stdout


def test_run_dry_run_writes_resolved_config(tmp_path: Path) -> None:
    env = {
        "PYTHONPATH": str(Path.cwd() / "src"),
        "COAST_DATA_ROOT": str(tmp_path / "data"),
        "COAST_MODEL_ROOT": str(tmp_path / "models"),
        "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
    }

    result = run_cli("run", "--experiment", "paper/mevis_v1_main", "--dry-run", cwd=Path.cwd(), env=env)

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["method"]["name"] == "coast_paper61_7"
    assert payload["dataset"]["name"] == "mevis"
    assert payload["method"]["clip_sampling_min_gap"] == 2


def test_qframe_dry_run_resolves_without_importing_torch(tmp_path: Path) -> None:
    env = {
        "PYTHONPATH": str(Path.cwd() / "src"),
        "COAST_DATA_ROOT": str(tmp_path / "data" / "video_datas"),
        "COAST_MODEL_ROOT": str(tmp_path / "models"),
        "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
        "COAST_LONGCLIP_ROOT": str(tmp_path / "Long-CLIP"),
    }

    result = run_cli(
        "run",
        "--experiment",
        "paper/mevis_v1_main",
        "--scoring-mode",
        "qframe",
        "--dry-run",
        cwd=Path.cwd(),
        env=env,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["runtime"]["scoring_mode"] == "qframe"
    assert payload["paths"]["data_root"] == str(tmp_path / "data")


def test_qframe_run_fails_fast_when_runtime_is_unavailable(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    meta_dir = data_root / "video_datas" / "mevis" / "valid_u"
    frame_dir = meta_dir / "JPEGImages" / "vid1"
    frame_dir.mkdir(parents=True)
    (frame_dir / "00000.jpg").write_bytes(b"fake")
    (meta_dir / "meta_expressions.json").write_text(
        json.dumps({"videos": {"vid1": {"frames": ["00000"], "expressions": {"0": {"exp": "object"}}}}})
    )
    env = {
        "PYTHONPATH": str(Path.cwd() / "src"),
        "COAST_DATA_ROOT": str(data_root),
        "COAST_MODEL_ROOT": str(tmp_path / "models"),
        "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
        "COAST_LONGCLIP_ROOT": str(tmp_path / "missing-longclip"),
    }

    result = run_cli(
        "run",
        "--experiment",
        "paper/mevis_v1_main",
        "--stage",
        "stage1",
        "--scoring-mode",
        "qframe",
        "--run-id",
        "qframe",
        cwd=Path.cwd(),
        env=env,
    )

    assert result.returncode == 2
    assert "Long-CLIP repo is missing" in result.stderr
    assert not (tmp_path / "runs" / "paper_mevis_v1_main" / "qframe").exists()


def test_stage1_run_writes_artifacts_and_resumes_without_changing_selected_keys(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    meta_dir = data_root / "video_datas" / "mevis" / "valid_u"
    frame_dir = meta_dir / "JPEGImages" / "vid1"
    frame_dir.mkdir(parents=True)
    for idx in range(8):
        (frame_dir / f"{idx:05d}.jpg").write_bytes(b"fake")
    (meta_dir / "meta_expressions.json").write_text(
        json.dumps(
            {
                "videos": {
                    "vid1": {
                        "frames": [f"{idx:05d}" for idx in range(8)],
                        "expressions": {
                            "0": {
                                "exp": "the dog jumps and then sits",
                                "anno_id": [1],
                            }
                        },
                    }
                }
            }
        )
    )
    env = {
        "PYTHONPATH": str(Path.cwd() / "src"),
        "COAST_DATA_ROOT": str(data_root),
        "COAST_MODEL_ROOT": str(tmp_path / "models"),
        "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
    }

    first = run_cli(
        "run",
        "--experiment",
        "paper/mevis_v1_main",
        "--stage",
        "stage1",
        "--run-id",
        "smoke",
        cwd=Path.cwd(),
        env=env,
    )
    second = run_cli(
        "run",
        "--experiment",
        "paper/mevis_v1_main",
        "--stage",
        "stage1",
        "--run-id",
        "smoke",
        cwd=Path.cwd(),
        env=env,
    )

    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    run_dir = tmp_path / "runs" / "paper_mevis_v1_main" / "smoke"
    artifact = run_dir / "artifacts" / "stage1" / "mevis__vid1__0.json"
    assert artifact.exists()
    payload = json.loads(artifact.read_text())
    assert payload["sample_key"] == "mevis/vid1/0"
    assert payload["selected_clip_indices"] == [2, 3, 4, 5, 6]
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["stage1_completed"] == 1
    assert summary["stage1_failed"] == 0
    assert summary["mean_selected_frames"] == 5
    assert (run_dir / "selected_keys.txt").read_text().strip() == "mevis/vid1/0"
