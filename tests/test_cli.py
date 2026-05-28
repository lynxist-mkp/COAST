from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from coast.cache import CacheManager
from coast.config import load_resolved_config
from coast.datasets import SampleEntry, sample_key
from coast.evaluation import load_gt_resources
from coast.segmentation import StageTwoResult, sample_artifact_dir_name
from coast.tracking import RunState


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


def test_run_dry_run_applies_stage2_parallel_override_for_lisa_backend(tmp_path: Path) -> None:
    env = {
        "PYTHONPATH": str(Path.cwd() / "src"),
        "COAST_DATA_ROOT": str(tmp_path / "data"),
        "COAST_MODEL_ROOT": str(tmp_path / "models"),
        "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
    }

    result = run_cli(
        "run",
        "--backend",
        "lisa",
        "--stage",
        "stage2",
        "--stage2-parallel-workers",
        "2",
        "--dry-run",
        cwd=Path.cwd(),
        env=env,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["backend"]["name"] == "lisa"
    assert payload["runtime"]["stage2_parallel_workers"] == 2


def test_run_dry_run_keeps_sa2va_parallel_alias_for_compatibility(tmp_path: Path) -> None:
    env = {
        "PYTHONPATH": str(Path.cwd() / "src"),
        "COAST_DATA_ROOT": str(tmp_path / "data"),
        "COAST_MODEL_ROOT": str(tmp_path / "models"),
        "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
    }

    result = run_cli(
        "run",
        "--backend",
        "sa2va",
        "--stage",
        "stage2",
        "--sa2va-parallel-workers",
        "3",
        "--dry-run",
        cwd=Path.cwd(),
        env=env,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["backend"]["name"] == "sa2va"
    assert payload["runtime"]["stage2_parallel_workers"] == 3


def test_resolve_keys_file_fails_when_missing_unless_ignored(tmp_path: Path) -> None:
    from coast.cli import _resolve_keys_file
    from coast.config import ConfigError

    missing = tmp_path / "keys" / "missing.txt"

    try:
        _resolve_keys_file(str(missing), tmp_path, ignore_missing=False)
    except ConfigError as exc:
        assert "Selected keys file is missing" in str(exc)
    else:
        raise AssertionError("missing keys file should fail")

    assert _resolve_keys_file(str(missing), tmp_path, ignore_missing=True) is None


def test_run_stage_init_succeeds_with_existing_paper_keys_file(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    meta_dir = data_root / "video_datas" / "mevis" / "valid_u"
    frame_dir = meta_dir / "JPEGImages" / "05d60d664d0d"
    frame_dir.mkdir(parents=True)
    (frame_dir / "00000.jpg").write_bytes(b"fake")
    (meta_dir / "meta_expressions.json").write_text(
        json.dumps({"videos": {"05d60d664d0d": {"frames": ["00000"], "expressions": {"0": {"exp": "object"}}}}})
    )
    env = {
        "PYTHONPATH": str(Path.cwd() / "src"),
        "COAST_DATA_ROOT": str(data_root),
        "COAST_MODEL_ROOT": str(tmp_path / "models"),
        "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
    }

    result = run_cli("run", "--experiment", "paper/mevis_v1_main", "--stage", "init", cwd=Path.cwd(), env=env)

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["selected"] == 1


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
        "--method",
        "coast_test_no_chunker",
        "--stage",
        "stage1",
        "--scoring-mode",
        "qframe",
        "--run-id",
        "qframe",
        "--ignore-missing-keys",
        cwd=Path.cwd(),
        env=env,
    )

    assert result.returncode == 2
    assert "Long-CLIP repo is missing" in result.stderr
    assert not (tmp_path / "runs" / "paper_mevis_v1_main" / "qframe").exists()


def test_stage1_run_fails_fast_when_mllm_chunker_runtime_is_unavailable(tmp_path: Path) -> None:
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
                        "expressions": {"0": {"exp": "the dog jumps and then sits"}},
                    }
                }
            }
        )
    )
    env = {
        "PYTHONPATH": str(Path.cwd() / "src"),
        "COAST_DATA_ROOT": str(data_root),
        "COAST_MODEL_ROOT": str(tmp_path / "missing-models"),
        "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
    }

    result = run_cli(
        "run",
        "--experiment",
        "paper/mevis_v1_main",
        "--stage",
        "stage1",
        "--scoring-mode",
        "fake",
        "--run-id",
        "mllm-chunker-preflight",
        "--ignore-missing-keys",
        cwd=Path.cwd(),
        env=env,
    )

    assert result.returncode == 2
    assert "MLLM chunker model is missing" in result.stderr
    assert not (tmp_path / "runs" / "paper_mevis_v1_main" / "mllm-chunker-preflight").exists()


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
        "--method",
        "coast_test_no_chunker",
        "--stage",
        "stage1",
        "--run-id",
        "smoke",
        "--ignore-missing-keys",
        cwd=Path.cwd(),
        env=env,
    )
    second = run_cli(
        "run",
        "--experiment",
        "paper/mevis_v1_main",
        "--method",
        "coast_test_no_chunker",
        "--stage",
        "stage1",
        "--run-id",
        "smoke",
        "--ignore-missing-keys",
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


def test_build_mllm_chunker_runner_prefers_precomputed_outputs(tmp_path: Path, monkeypatch) -> None:
    from coast import cli

    cfg = load_resolved_config(
        experiment="paper/mevis_v1_main",
        project_root=Path.cwd(),
        env={
            "COAST_DATA_ROOT": str(tmp_path / "data"),
            "COAST_MODEL_ROOT": str(tmp_path / "models"),
            "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
        },
    )
    sample = SampleEntry(
        dataset="mevis",
        video="vid1",
        exp_id="0",
        sentence="the dog jumps and then sits",
        frame_dir=tmp_path / "frames",
        frame_names=[f"{idx:05d}" for idx in range(8)],
        anno_ids=[1],
    )
    precomputed = {
        sample_key(sample): (
            ["the dog jumps", "the dog sits"],
            [
                {
                    "id": 1,
                    "clause_text": "the dog jumps",
                    "target_entity": "the dog",
                    "motion": "jumps",
                    "context_entities": [],
                    "pose_or_attributes": [],
                    "expected_target_count": 1,
                },
                {
                    "id": 2,
                    "clause_text": "the dog sits",
                    "target_entity": "the dog",
                    "motion": "sits",
                    "context_entities": [],
                    "pose_or_attributes": [],
                    "expected_target_count": 1,
                },
            ],
            "mllm",
        )
    }

    monkeypatch.setattr(cli, "chunk_sample_with_mllm", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("runtime should not run")))

    runner = cli._build_mllm_chunker_runner(
        cfg,
        CacheManager(tmp_path / "cache"),
        precomputed_outputs=precomputed,
    )

    assert runner is not None
    assert runner(sample) == precomputed[sample_key(sample)]


def test_build_segmenter_supports_lisa_and_referdino(tmp_path: Path, monkeypatch) -> None:
    from coast import cli

    built: list[tuple[str, str]] = []

    class FakeLISASegmenter:
        def __init__(self, cfg):
            built.append(("lisa", cfg.backend.name))

    class FakeReferDINOSegmenter:
        def __init__(self, cfg):
            built.append(("referdino", cfg.backend.name))

    monkeypatch.setattr("coast.segmentation.backends.lisa.LISASegmenter", FakeLISASegmenter)
    monkeypatch.setattr("coast.segmentation.backends.referdino.ReferDINOSegmenter", FakeReferDINOSegmenter)

    env = {
        "COAST_DATA_ROOT": str(tmp_path / "data"),
        "COAST_MODEL_ROOT": str(tmp_path / "models"),
        "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
    }
    lisa_cfg = load_resolved_config(backend="lisa", project_root=Path.cwd(), env=env)
    referdino_cfg = load_resolved_config(backend="referdino", project_root=Path.cwd(), env=env)

    cli.build_segmenter(lisa_cfg)
    cli.build_segmenter(referdino_cfg)

    assert built == [("lisa", "lisa"), ("referdino", "referdino")]


def test_doctor_can_check_lisa_backend_paths(tmp_path: Path) -> None:
    env = {
        "PYTHONPATH": str(Path.cwd() / "src"),
        "COAST_DATA_ROOT": str(tmp_path / "data"),
        "COAST_MODEL_ROOT": str(tmp_path / "models"),
        "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
    }

    result = run_cli("doctor", "--backend", "lisa", cwd=Path.cwd(), env=env)

    assert result.returncode == 0, result.stderr
    assert "stage2: lisa:" in result.stdout


def test_doctor_can_check_referdino_backend_paths(tmp_path: Path) -> None:
    env = {
        "PYTHONPATH": str(Path.cwd() / "src"),
        "COAST_DATA_ROOT": str(tmp_path / "data"),
        "COAST_MODEL_ROOT": str(tmp_path / "models"),
        "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
    }

    result = run_cli("doctor", "--backend", "referdino", cwd=Path.cwd(), env=env)

    assert result.returncode == 0, result.stderr
    assert "stage2: referdino:" in result.stdout


def test_backend_path_validation_preserves_venv_symlink_path(tmp_path: Path) -> None:
    from coast.segmentation.backends.common import ensure_file

    target = tmp_path / "python-real"
    target.write_text("")
    venv_python = tmp_path / ".venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.symlink_to(target)

    resolved = ensure_file(venv_python, kind="python")

    assert resolved == venv_python


def test_referdino_longrvos_defaults_resolve_explicitly(tmp_path: Path) -> None:
    from coast.segmentation.backends.referdino import resolve_referdino_paths

    repo_root = tmp_path / "ReferDINO"
    (tmp_path / "models").mkdir()
    (repo_root / "configs").mkdir(parents=True)
    (repo_root / "configs" / "mevis_swinb.yaml").write_text("")
    (repo_root / "ckpt").mkdir(parents=True)
    (repo_root / "ckpt" / "ryt_mevis_swinb.pth").write_bytes(b"")
    env = {
        "COAST_DATA_ROOT": str(tmp_path / "data"),
        "COAST_MODEL_ROOT": str(tmp_path / "models"),
        "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
    }
    cfg = load_resolved_config(
        dataset="long_rvos",
        split="valid",
        backend="referdino",
        project_root=Path.cwd(),
        env=env,
    )

    config_path, checkpoint_path = resolve_referdino_paths(cfg)

    assert config_path.name == "mevis_swinb.yaml"
    assert checkpoint_path.name == "ryt_mevis_swinb.pth"


def test_precompute_mllm_chunker_outputs_skips_force_single_clause(tmp_path: Path, monkeypatch) -> None:
    from dataclasses import replace

    from coast import cli

    cfg = load_resolved_config(
        experiment="paper/mevis_v1_main",
        project_root=Path.cwd(),
        env={
            "COAST_DATA_ROOT": str(tmp_path / "data"),
            "COAST_MODEL_ROOT": str(tmp_path / "models"),
            "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
        },
    )
    cfg = replace(cfg, method=replace(cfg.method, force_single_clause=True))
    sample = SampleEntry(
        dataset="mevis",
        video="vid1",
        exp_id="0",
        sentence="the dog jumps and then sits",
        frame_dir=tmp_path / "frames",
        frame_names=[f"{idx:05d}" for idx in range(8)],
        anno_ids=[1],
    )

    monkeypatch.setattr(cli, "precompute_chunker_outputs", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("precompute should not run")))

    outputs = cli._precompute_mllm_chunker_outputs(
        cfg,
        CacheManager(tmp_path / "cache"),
        [sample],
    )

    assert outputs == {}


def test_stage2_run_writes_fake_backend_artifacts(tmp_path: Path, monkeypatch, capsys) -> None:
    from PIL import Image

    from coast import cli

    data_root = tmp_path / "data"
    meta_dir = data_root / "video_datas" / "mevis" / "valid_u"
    frame_dir = meta_dir / "JPEGImages" / "vid1"
    frame_dir.mkdir(parents=True)
    for idx in range(8):
        Image.new("RGB", (6, 4), color=(idx, idx, idx)).save(frame_dir / f"{idx:05d}.jpg")
    (meta_dir / "meta_expressions.json").write_text(
        json.dumps(
            {
                "videos": {
                    "vid1": {
                        "frames": [f"{idx:05d}" for idx in range(8)],
                        "expressions": {"0": {"exp": "the dog jumps and then sits", "anno_id": [1]}},
                    }
                }
            }
        )
    )
    (meta_dir / "mask_dict.json").write_text(
        json.dumps({"1": [{"size": [4, 6], "counts": [0, 24]} for _ in range(8)]})
    )
    monkeypatch.setenv("COAST_DATA_ROOT", str(data_root))
    monkeypatch.setenv("COAST_MODEL_ROOT", str(tmp_path / "models"))
    monkeypatch.setenv("COAST_OUTPUT_ROOT", str(tmp_path / "runs"))

    class FakeSegmenter:
        def predict_clip_masks(self, frames, text):
            return {
                "masks": np.ones((len(frames), frames[0].size[1], frames[0].size[0]), dtype=np.uint8),
                "prediction_text": f"fake:{text}",
            }

    monkeypatch.setattr(cli, "build_segmenter", lambda cfg: FakeSegmenter())
    monkeypatch.setattr(
        cli,
        "propagate_with_sam2",
        lambda *, frames, clip_indices, clip_masks, sam2_config, sam2_checkpoint, device, apply_postprocessing=True: np.ones(
            (len(frames), frames[0].size[1], frames[0].size[0]), dtype=np.uint8
        ),
    )

    exit_code = cli.main(
        [
            "run",
            "--experiment",
            "paper/mevis_v1_main",
            "--method",
            "coast_test_no_chunker",
            "--stage",
            "stage2",
            "--run-id",
            "stage2",
            "--max-samples",
            "1",
            "--ignore-missing-keys",
        ]
    )
    second_exit_code = cli.main(
        [
            "run",
            "--experiment",
            "paper/mevis_v1_main",
            "--method",
            "coast_test_no_chunker",
            "--stage",
            "stage2",
            "--run-id",
            "stage2",
            "--max-samples",
            "1",
            "--ignore-missing-keys",
        ]
    )

    assert exit_code == 0
    assert second_exit_code == 0
    _ = capsys.readouterr()
    run_dir = tmp_path / "runs" / "paper_mevis_v1_main" / "stage2"
    result_path = run_dir / "artifacts" / "stage2" / "mevis__vid1__0" / "result.json"
    assert result_path.exists()
    payload = json.loads(result_path.read_text())
    assert payload["clip_indices"] == [2, 3, 4, 5, 6]
    assert (run_dir / "artifacts" / "stage2" / "mevis__vid1__0" / "clip_masks.npy").exists()
    assert (run_dir / "artifacts" / "stage2" / "mevis__vid1__0" / "full_masks.npy").exists()
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["stage2_completed"] == 1
    assert summary["stage2_failed"] == 0
    assert summary["stage2_backend"] == "sa2va"
    assert summary["metrics_count"] == 1
    assert summary["J"] == 1.0
    assert summary["F"] == 1.0
    assert summary["J&F"] == 1.0
    metric_lines = (run_dir / "metrics.jsonl").read_text().splitlines()
    assert len(metric_lines) == 1
    metric = json.loads(metric_lines[0])
    assert metric["sample_key"] == "mevis/vid1/0"
    assert metric["mask_path"].endswith("full_masks.npy")
    state = json.loads((run_dir / "state.json").read_text())
    assert state["metrics"]["mevis/vid1/0"]["J&F"] == 1.0


def test_stage2_cached_parallel_lisa_backend_uses_stage2_worker_pipeline(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image

    from coast import cli

    data_root = tmp_path / "data"
    meta_dir = data_root / "video_datas" / "mevis" / "valid_u"
    frame_dir = meta_dir / "JPEGImages" / "vid1"
    frame_dir.mkdir(parents=True)
    for idx in range(8):
        Image.new("RGB", (6, 4), color=(idx, idx, idx)).save(frame_dir / f"{idx:05d}.jpg")
    (meta_dir / "meta_expressions.json").write_text(
        json.dumps(
            {
                "videos": {
                    "vid1": {
                        "frames": [f"{idx:05d}" for idx in range(8)],
                        "expressions": {"0": {"exp": "the dog jumps and then sits", "anno_id": [1]}},
                    }
                }
            }
        )
    )
    (meta_dir / "mask_dict.json").write_text(
        json.dumps({"1": [{"size": [4, 6], "counts": [0, 24]} for _ in range(8)]})
    )
    monkeypatch.setenv("COAST_DATA_ROOT", str(data_root))
    monkeypatch.setenv("COAST_MODEL_ROOT", str(tmp_path / "models"))
    monkeypatch.setenv("COAST_OUTPUT_ROOT", str(tmp_path / "runs"))

    class InlineExecutor:
        def __init__(self, *args, **kwargs):
            initializer = kwargs.get("initializer")
            initargs = kwargs.get("initargs", ())
            if initializer is not None:
                initializer(*initargs)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def map(self, func, iterable, chunksize=1):
            return [func(item) for item in iterable]

    def fake_stage2_worker(payload):
        clip_mask_path = Path(str(payload["clip_mask_path"]))
        clip_mask_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(clip_mask_path, np.ones((5, 4, 6), dtype=np.uint8))
        cache_dir = Path(str(payload["clip_cache_dir"]))
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_dir / "clip_masks.npy", np.ones((5, 4, 6), dtype=np.uint8))
        (cache_dir / "result.json").write_text(
            json.dumps(
                {
                    "fingerprint": str(payload["clip_fp"]),
                    "sample_key": str(payload["key"]),
                    "clip_indices": list(payload["clip_indices"]),
                    "prediction_text": "lisa-parallel",
                }
            )
        )
        return {
            "status": "ok",
            "prediction_text": "lisa-parallel",
            "clip_indices": list(payload["clip_indices"]),
        }

    monkeypatch.setattr(cli, "ProcessPoolExecutor", InlineExecutor)
    monkeypatch.setattr(cli, "_stage2_worker_count", lambda cfg, job_count: 2)
    monkeypatch.setattr(cli, "_init_stage2_backend_worker", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "_stage2_backend_clip_mask_worker", fake_stage2_worker)
    monkeypatch.setattr(
        cli,
        "propagate_with_sam2",
        lambda *, frames, clip_indices, clip_masks, sam2_config, sam2_checkpoint, device, apply_postprocessing=True: np.ones(
            (len(frames), frames[0].size[1], frames[0].size[0]), dtype=np.uint8
        ),
    )

    exit_code = cli.main(
        [
            "run",
            "--backend",
            "lisa",
            "--experiment",
            "paper/mevis_v1_main",
            "--method",
            "coast_test_no_chunker",
            "--stage",
            "stage2",
            "--run-id",
            "lisa_parallel",
            "--max-samples",
            "1",
            "--ignore-missing-keys",
            "--stage2-parallel-workers",
            "2",
        ]
    )

    assert exit_code == 0
    run_dir = tmp_path / "runs" / "paper_mevis_v1_main" / "lisa_parallel"
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["stage2_backend"] == "lisa"
    assert summary["stage2_completed"] == 1


def test_stage2_cached_parallel_referdino_backend_uses_stage2_worker_pipeline(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image

    from coast import cli

    data_root = tmp_path / "data"
    meta_dir = data_root / "video_datas" / "mevis" / "valid_u"
    frame_dir = meta_dir / "JPEGImages" / "vid1"
    frame_dir.mkdir(parents=True)
    for idx in range(8):
        Image.new("RGB", (6, 4), color=(idx, idx, idx)).save(frame_dir / f"{idx:05d}.jpg")
    (meta_dir / "meta_expressions.json").write_text(
        json.dumps(
            {
                "videos": {
                    "vid1": {
                        "frames": [f"{idx:05d}" for idx in range(8)],
                        "expressions": {"0": {"exp": "the dog jumps and then sits", "anno_id": [1]}},
                    }
                }
            }
        )
    )
    (meta_dir / "mask_dict.json").write_text(
        json.dumps({"1": [{"size": [4, 6], "counts": [0, 24]} for _ in range(8)]})
    )
    monkeypatch.setenv("COAST_DATA_ROOT", str(data_root))
    monkeypatch.setenv("COAST_MODEL_ROOT", str(tmp_path / "models"))
    monkeypatch.setenv("COAST_OUTPUT_ROOT", str(tmp_path / "runs"))

    class InlineExecutor:
        def __init__(self, *args, **kwargs):
            initializer = kwargs.get("initializer")
            initargs = kwargs.get("initargs", ())
            if initializer is not None:
                initializer(*initargs)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def map(self, func, iterable, chunksize=1):
            return [func(item) for item in iterable]

    def fake_stage2_worker(payload):
        clip_mask_path = Path(str(payload["clip_mask_path"]))
        clip_mask_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(clip_mask_path, np.ones((5, 4, 6), dtype=np.uint8))
        cache_dir = Path(str(payload["clip_cache_dir"]))
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_dir / "clip_masks.npy", np.ones((5, 4, 6), dtype=np.uint8))
        (cache_dir / "result.json").write_text(
            json.dumps(
                {
                    "fingerprint": str(payload["clip_fp"]),
                    "sample_key": str(payload["key"]),
                    "clip_indices": list(payload["clip_indices"]),
                    "prediction_text": "referdino-parallel",
                }
            )
        )
        return {
            "status": "ok",
            "prediction_text": "referdino-parallel",
            "clip_indices": list(payload["clip_indices"]),
        }

    monkeypatch.setattr(cli, "ProcessPoolExecutor", InlineExecutor)
    monkeypatch.setattr(cli, "_stage2_worker_count", lambda cfg, job_count: 2)
    monkeypatch.setattr(cli, "_init_stage2_backend_worker", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "_stage2_backend_clip_mask_worker", fake_stage2_worker)
    monkeypatch.setattr(
        cli,
        "propagate_with_sam2",
        lambda *, frames, clip_indices, clip_masks, sam2_config, sam2_checkpoint, device, apply_postprocessing=True: np.ones(
            (len(frames), frames[0].size[1], frames[0].size[0]), dtype=np.uint8
        ),
    )

    exit_code = cli.main(
        [
            "run",
            "--backend",
            "referdino",
            "--experiment",
            "paper/mevis_v1_main",
            "--method",
            "coast_test_no_chunker",
            "--stage",
            "stage2",
            "--run-id",
            "referdino_parallel",
            "--max-samples",
            "1",
            "--ignore-missing-keys",
            "--stage2-parallel-workers",
            "2",
        ]
    )

    assert exit_code == 0
    run_dir = tmp_path / "runs" / "paper_mevis_v1_main" / "referdino_parallel"
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["stage2_backend"] == "referdino"
    assert summary["stage2_completed"] == 1


def test_parallel_result_only_repair_writes_metric_and_marks_completed(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image

    from coast import cli

    data_root = tmp_path / "data"
    meta_dir = data_root / "video_datas" / "mevis" / "valid_u"
    frame_dir = meta_dir / "JPEGImages" / "vid1"
    frame_dir.mkdir(parents=True)
    for idx in range(4):
        Image.new("RGB", (4, 4), color=(idx, idx, idx)).save(frame_dir / f"{idx:05d}.jpg")
    (meta_dir / "meta_expressions.json").write_text(
        json.dumps(
            {
                "videos": {
                    "vid1": {
                        "frames": [f"{idx:05d}" for idx in range(4)],
                        "expressions": {"0": {"exp": "the object", "anno_id": [1]}},
                    }
                }
            }
        )
    )
    (meta_dir / "mask_dict.json").write_text(
        json.dumps({"1": [{"size": [4, 4], "counts": [0, 16]} for _ in range(4)]})
    )
    monkeypatch.setenv("COAST_STAGE2_REPAIR_WORKERS", "1")

    sample = SampleEntry(
        dataset="mevis",
        video="vid1",
        exp_id="0",
        sentence="the object",
        frame_dir=frame_dir,
        frame_names=[f"{idx:05d}" for idx in range(4)],
        anno_ids=[1],
    )
    run_dir = tmp_path / "runs" / "paper_mevis_v1_main" / "repair"
    stage2_artifact_dir = run_dir / "artifacts" / "stage2"
    sample_dir = stage2_artifact_dir / sample_artifact_dir_name(sample_key(sample))
    sample_dir.mkdir(parents=True, exist_ok=True)
    result = StageTwoResult(
        sample_key=sample_key(sample),
        backend="sa2va",
        backend_runtime_mode="builtin",
        stage1_artifact="artifacts/stage1/mevis__vid1__0.json",
        clip_indices=[0, 1, 2, 3],
        clip_mask_path=str((sample_dir / "clip_masks.npy").relative_to(run_dir)),
        full_mask_path=str((sample_dir / "full_masks.npy").relative_to(run_dir)),
        prediction_text="",
        warnings=[],
    )
    result.write_json(sample_dir / "result.json")
    np.save(sample_dir / "clip_masks.npy", np.ones((4, 4, 4), dtype=np.uint8))
    np.save(sample_dir / "full_masks.npy", np.ones((4, 4, 4), dtype=np.uint8))

    state = RunState(path=run_dir / "state.json", selected=[sample_key(sample)])
    metrics_path = run_dir / "metrics.jsonl"
    run_log = run_dir / "logs" / "run.log"
    gt_resources = load_gt_resources(["mevis"], data_root, "valid_u")

    repaired, missing_gt, repair_failed = cli._parallel_repair_result_only_samples(
        samples=[sample],
        run_dir=run_dir,
        state=state,
        metrics_path=metrics_path,
        gt_resources=gt_resources,
        run_log=run_log,
    )

    assert (repaired, missing_gt, repair_failed) == (1, 0, 0)
    assert state.metrics[sample_key(sample)]["J&F"] == 1.0
    assert sample_key(sample) in state.completed
    assert "sample_repaired" in run_log.read_text()
    assert len(metrics_path.read_text().splitlines()) == 1


def test_stage2_run_reuses_global_cache_for_new_run_id(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image

    from coast import cli

    data_root = tmp_path / "data"
    meta_dir = data_root / "video_datas" / "mevis" / "valid_u"
    frame_dir = meta_dir / "JPEGImages" / "vid1"
    frame_dir.mkdir(parents=True)
    for idx in range(8):
        Image.new("RGB", (6, 4), color=(idx, idx, idx)).save(frame_dir / f"{idx:05d}.jpg")
    (meta_dir / "meta_expressions.json").write_text(
        json.dumps(
            {
                "videos": {
                    "vid1": {
                        "frames": [f"{idx:05d}" for idx in range(8)],
                        "expressions": {"0": {"exp": "the dog jumps and then sits", "anno_id": [1]}},
                    }
                }
            }
        )
    )
    (meta_dir / "mask_dict.json").write_text(
        json.dumps({"1": [{"size": [4, 6], "counts": [0, 24]} for _ in range(8)]})
    )
    monkeypatch.setenv("COAST_DATA_ROOT", str(data_root))
    monkeypatch.setenv("COAST_MODEL_ROOT", str(tmp_path / "models"))
    monkeypatch.setenv("COAST_OUTPUT_ROOT", str(tmp_path / "runs"))

    calls = {"segmenter": 0, "sam2": 0}

    class CountingSegmenter:
        def predict_clip_masks(self, frames, text):
            calls["segmenter"] += 1
            return {
                "masks": np.ones((len(frames), frames[0].size[1], frames[0].size[0]), dtype=np.uint8),
                "prediction_text": f"fake:{text}",
            }

    monkeypatch.setattr(cli, "build_segmenter", lambda cfg: CountingSegmenter())
    monkeypatch.setattr(
        cli,
        "propagate_with_sam2",
        lambda *, frames, clip_indices, clip_masks, sam2_config, sam2_checkpoint, device, apply_postprocessing=True: (
            calls.__setitem__("sam2", calls["sam2"] + 1)
            or np.ones((len(frames), frames[0].size[1], frames[0].size[0]), dtype=np.uint8)
        ),
    )

    first = cli.main(
        [
            "run",
            "--experiment",
            "paper/mevis_v1_main",
            "--method",
            "coast_test_no_chunker",
            "--stage",
            "stage2",
            "--run-id",
            "cache_a",
            "--max-samples",
            "1",
            "--ignore-missing-keys",
        ]
    )
    assert first == 0
    assert calls == {"segmenter": 1, "sam2": 1}

    class FailingSegmenter:
        def predict_clip_masks(self, frames, text):
            raise AssertionError("segmenter should not be called on cache hit")

    monkeypatch.setattr(cli, "build_segmenter", lambda cfg: FailingSegmenter())
    monkeypatch.setattr(
        cli,
        "propagate_with_sam2",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("sam2 should not be called on cache hit")),
    )

    second = cli.main(
        [
            "run",
            "--experiment",
            "paper/mevis_v1_main",
            "--method",
            "coast_test_no_chunker",
            "--stage",
            "stage2",
            "--run-id",
            "cache_b",
            "--max-samples",
            "1",
            "--ignore-missing-keys",
        ]
    )

    assert second == 0
    run_dir = tmp_path / "runs" / "paper_mevis_v1_main" / "cache_b"
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["cache_enabled"] is True
    assert summary["cache_hits"] > 0
    assert summary["clip_mask_cached"] == 1
    assert summary["full_mask_cached"] == 1
    restored_full_mask = run_dir / "artifacts" / "stage2" / "mevis__vid1__0" / "full_masks.npy"
    assert restored_full_mask.exists()

    restored_full_mask.unlink()
    (run_dir / "metrics.jsonl").unlink()
    third = cli.main(
        [
            "run",
            "--experiment",
            "paper/mevis_v1_main",
            "--method",
            "coast_test_no_chunker",
            "--stage",
            "stage2",
            "--run-id",
            "cache_b",
            "--max-samples",
            "1",
            "--ignore-missing-keys",
        ]
    )
    assert third == 0
    assert restored_full_mask.exists()
    assert len((run_dir / "metrics.jsonl").read_text().splitlines()) == 1

    monkeypatch.setattr(cli, "build_segmenter", lambda cfg: CountingSegmenter())
    monkeypatch.setattr(
        cli,
        "propagate_with_sam2",
        lambda *, frames, clip_indices, clip_masks, sam2_config, sam2_checkpoint, device, apply_postprocessing=True: (
            calls.__setitem__("sam2", calls["sam2"] + 1)
            or np.ones((len(frames), frames[0].size[1], frames[0].size[0]), dtype=np.uint8)
        ),
    )
    refreshed = cli.main(
        [
            "run",
            "--experiment",
            "paper/mevis_v1_main",
            "--method",
            "coast_test_no_chunker",
            "--stage",
            "stage2",
            "--run-id",
            "cache_refresh",
            "--max-samples",
            "1",
            "--ignore-missing-keys",
            "--refresh-cache",
        ]
    )
    assert refreshed == 0
    assert calls == {"segmenter": 2, "sam2": 2}


def test_stage2_no_cache_preserves_backend_execution(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image

    from coast import cli

    data_root = tmp_path / "data"
    meta_dir = data_root / "video_datas" / "mevis" / "valid_u"
    frame_dir = meta_dir / "JPEGImages" / "vid1"
    frame_dir.mkdir(parents=True)
    for idx in range(8):
        Image.new("RGB", (6, 4), color=(idx, idx, idx)).save(frame_dir / f"{idx:05d}.jpg")
    (meta_dir / "meta_expressions.json").write_text(
        json.dumps(
            {
                "videos": {
                    "vid1": {
                        "frames": [f"{idx:05d}" for idx in range(8)],
                        "expressions": {"0": {"exp": "the dog jumps and then sits"}},
                    }
                }
            }
        )
    )
    monkeypatch.setenv("COAST_DATA_ROOT", str(data_root))
    monkeypatch.setenv("COAST_MODEL_ROOT", str(tmp_path / "models"))
    monkeypatch.setenv("COAST_OUTPUT_ROOT", str(tmp_path / "runs"))

    class FailingSegmenter:
        def predict_clip_masks(self, frames, text):
            raise RuntimeError("backend still runs without cache")

    monkeypatch.setattr(cli, "build_segmenter", lambda cfg: FailingSegmenter())

    exit_code = cli.main(
        [
            "run",
            "--experiment",
            "paper/mevis_v1_main",
            "--method",
            "coast_test_no_chunker",
            "--stage",
            "stage2",
            "--run-id",
            "no_cache",
            "--max-samples",
            "1",
            "--ignore-missing-keys",
            "--no-cache",
        ]
    )

    assert exit_code == 1
    summary = json.loads((tmp_path / "runs" / "paper_mevis_v1_main" / "no_cache" / "summary.json").read_text())
    assert summary["cache_enabled"] is False
    assert summary["stage2_failed"] == 1


def test_stage2_retry_mode_failed_retries_only_failed_samples_and_logs(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image

    from coast import cli

    data_root = tmp_path / "data"
    meta_dir = data_root / "video_datas" / "mevis" / "valid_u"
    frame_dir = meta_dir / "JPEGImages" / "vid1"
    frame_dir.mkdir(parents=True)
    for idx in range(8):
        Image.new("RGB", (6, 4), color=(idx, idx, idx)).save(frame_dir / f"{idx:05d}.jpg")
    (meta_dir / "meta_expressions.json").write_text(
        json.dumps(
            {
                "videos": {
                    "vid1": {
                        "frames": [f"{idx:05d}" for idx in range(8)],
                        "expressions": {
                            "0": {"exp": "keep me", "anno_id": [1]},
                            "1": {"exp": "retry me", "anno_id": [2]},
                        },
                    }
                }
            }
        )
    )
    (meta_dir / "mask_dict.json").write_text(
        json.dumps({"1": [{"size": [4, 6], "counts": [0, 24]} for _ in range(8)], "2": [{"size": [4, 6], "counts": [0, 24]} for _ in range(8)]})
    )
    monkeypatch.setenv("COAST_DATA_ROOT", str(data_root))
    monkeypatch.setenv("COAST_MODEL_ROOT", str(tmp_path / "models"))
    monkeypatch.setenv("COAST_OUTPUT_ROOT", str(tmp_path / "runs"))

    class FirstPassSegmenter:
        def predict_clip_masks(self, frames, text):
            if text == "retry me":
                raise RuntimeError("backend failed")
            return {"masks": np.ones((len(frames), frames[0].size[1], frames[0].size[0]), dtype=np.uint8)}

    monkeypatch.setattr(cli, "build_segmenter", lambda cfg: FirstPassSegmenter())
    monkeypatch.setattr(
        cli,
        "propagate_with_sam2",
        lambda *, frames, clip_indices, clip_masks, sam2_config, sam2_checkpoint, device, apply_postprocessing=True: np.ones(
            (len(frames), frames[0].size[1], frames[0].size[0]), dtype=np.uint8
        ),
    )

    first = cli.main(
        [
            "run",
            "--experiment",
            "paper/mevis_v1_main",
            "--method",
            "coast_test_no_chunker",
            "--stage",
            "stage2",
            "--run-id",
            "retry_failed",
            "--max-samples",
            "2",
            "--ignore-missing-keys",
        ]
    )
    assert first == 1

    calls: list[str] = []

    class RetryOnlyFailedSegmenter:
        def predict_clip_masks(self, frames, text):
            calls.append(text)
            if text != "retry me":
                raise AssertionError("completed sample should not be retried")
            return {"masks": np.ones((len(frames), frames[0].size[1], frames[0].size[0]), dtype=np.uint8)}

    monkeypatch.setattr(cli, "build_segmenter", lambda cfg: RetryOnlyFailedSegmenter())

    second = cli.main(
        [
            "run",
            "--experiment",
            "paper/mevis_v1_main",
            "--method",
            "coast_test_no_chunker",
            "--stage",
            "stage2",
            "--run-id",
            "retry_failed",
            "--max-samples",
            "2",
            "--ignore-missing-keys",
            "--retry-mode",
            "failed",
        ]
    )

    assert second == 0
    assert calls == ["retry me"]
    run_dir = tmp_path / "runs" / "paper_mevis_v1_main" / "retry_failed"
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["retry_mode"] == "failed"
    assert summary["retry_selected_count"] == 1
    assert summary["execution_count"] == 1
    assert summary["stage2_failed"] == 0
    log_entries = [json.loads(line) for line in (run_dir / "logs" / "run.log").read_text().splitlines() if line.strip()]
    assert any(entry["event"] == "run_start" and entry["retry_mode"] == "failed" for entry in log_entries)
    assert any(entry["event"] == "stage_start" and entry["stage"] == "stage2" for entry in log_entries)
    assert any(entry["event"] == "cache_hit" for entry in log_entries)
    assert any(entry["event"] == "sample_failed" and entry["key"] == "mevis/vid1/1" for entry in log_entries)


def test_stage2_retry_mode_missing_skips_missing_gt_and_retries_incomplete_samples(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image

    from coast import cli

    data_root = tmp_path / "data"
    meta_dir = data_root / "video_datas" / "mevis" / "valid_u"
    frame_dir = meta_dir / "JPEGImages" / "vid1"
    frame_dir.mkdir(parents=True)
    for idx in range(8):
        Image.new("RGB", (6, 4), color=(idx, idx, idx)).save(frame_dir / f"{idx:05d}.jpg")
    (meta_dir / "meta_expressions.json").write_text(
        json.dumps(
            {
                "videos": {
                    "vid1": {
                        "frames": [f"{idx:05d}" for idx in range(8)],
                        "expressions": {
                            "0": {"exp": "complete me", "anno_id": [1]},
                            "1": {"exp": "missing gt", "anno_id": [2]},
                            "2": {"exp": "retry me", "anno_id": [3]},
                        },
                    }
                }
            }
        )
    )
    (meta_dir / "mask_dict.json").write_text(
        json.dumps({"1": [{"size": [4, 6], "counts": [0, 24]} for _ in range(8)], "3": [{"size": [4, 6], "counts": [0, 24]} for _ in range(8)]})
    )
    monkeypatch.setenv("COAST_DATA_ROOT", str(data_root))
    monkeypatch.setenv("COAST_MODEL_ROOT", str(tmp_path / "models"))
    monkeypatch.setenv("COAST_OUTPUT_ROOT", str(tmp_path / "runs"))

    class FirstPassSegmenter:
        def predict_clip_masks(self, frames, text):
            if text == "retry me":
                raise RuntimeError("backend failed")
            return {"masks": np.ones((len(frames), frames[0].size[1], frames[0].size[0]), dtype=np.uint8)}

    monkeypatch.setattr(cli, "build_segmenter", lambda cfg: FirstPassSegmenter())
    monkeypatch.setattr(
        cli,
        "propagate_with_sam2",
        lambda *, frames, clip_indices, clip_masks, sam2_config, sam2_checkpoint, device, apply_postprocessing=True: np.ones(
            (len(frames), frames[0].size[1], frames[0].size[0]), dtype=np.uint8
        ),
    )

    first = cli.main(
        [
            "run",
            "--experiment",
            "paper/mevis_v1_main",
            "--method",
            "coast_test_no_chunker",
            "--stage",
            "stage2",
            "--run-id",
            "retry_missing",
            "--max-samples",
            "3",
            "--ignore-missing-keys",
        ]
    )
    assert first == 1

    calls: list[str] = []

    class RetryOnlyIncompleteSegmenter:
        def predict_clip_masks(self, frames, text):
            calls.append(text)
            if text != "retry me":
                raise AssertionError("complete and missing-gt samples should not be retried")
            return {"masks": np.ones((len(frames), frames[0].size[1], frames[0].size[0]), dtype=np.uint8)}

    monkeypatch.setattr(cli, "build_segmenter", lambda cfg: RetryOnlyIncompleteSegmenter())

    second = cli.main(
        [
            "run",
            "--experiment",
            "paper/mevis_v1_main",
            "--method",
            "coast_test_no_chunker",
            "--stage",
            "stage2",
            "--run-id",
            "retry_missing",
            "--max-samples",
            "3",
            "--ignore-missing-keys",
            "--retry-mode",
            "missing",
        ]
    )

    assert second == 0
    assert calls == ["retry me"]
    run_dir = tmp_path / "runs" / "paper_mevis_v1_main" / "retry_missing"
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["retry_mode"] == "missing"
    assert summary["retry_selected_count"] == 1
    assert summary["execution_count"] == 1
    assert summary["missing_gt"] == 0
    log_entries = [json.loads(line) for line in (run_dir / "logs" / "run.log").read_text().splitlines() if line.strip()]
    assert any(entry["event"] == "run_start" and entry["retry_mode"] == "missing" for entry in log_entries)
    assert any(entry["event"] == "sample_skipped" and entry["reason"] == "missing_gt" for entry in log_entries)
    assert any(entry["event"] == "cache_hit" for entry in log_entries)


def test_stage2_cache_executes_in_batch_phases(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image

    from coast import cli

    data_root = tmp_path / "data"
    meta_dir = data_root / "video_datas" / "mevis" / "valid_u"
    for video, count in {"vid1": 8, "vid2": 9}.items():
        frame_dir = meta_dir / "JPEGImages" / video
        frame_dir.mkdir(parents=True)
        for idx in range(count):
            Image.new("RGB", (6, 4), color=(idx, idx, idx)).save(frame_dir / f"{idx:05d}.jpg")
    (meta_dir / "meta_expressions.json").write_text(
        json.dumps(
            {
                "videos": {
                    "vid1": {
                        "frames": [f"{idx:05d}" for idx in range(8)],
                        "expressions": {"0": {"exp": "the dog jumps and then sits"}},
                    },
                    "vid2": {
                        "frames": [f"{idx:05d}" for idx in range(9)],
                        "expressions": {"0": {"exp": "the cat runs and then stops"}},
                    },
                }
            }
        )
    )
    monkeypatch.setenv("COAST_DATA_ROOT", str(data_root))
    monkeypatch.setenv("COAST_MODEL_ROOT", str(tmp_path / "models"))
    monkeypatch.setenv("COAST_OUTPUT_ROOT", str(tmp_path / "runs"))

    order: list[str] = []

    class OrderedScorer:
        def score_sample(self, sample_key, clauses, frame_count, frame_indices):
            order.append("score")
            return {clause: {idx: float(idx + 1) for idx in frame_indices} for clause in clauses}

    class OrderedSegmenter:
        def predict_clip_masks(self, frames, text):
            order.append("clip")
            return {"masks": np.ones((len(frames), frames[0].size[1], frames[0].size[0]), dtype=np.uint8)}

    monkeypatch.setattr(cli, "_build_scorer", lambda scoring_mode, scores_file, cfg: OrderedScorer())
    monkeypatch.setattr(cli, "build_segmenter", lambda cfg: OrderedSegmenter())
    monkeypatch.setattr(
        cli,
        "propagate_with_sam2",
        lambda *, frames, clip_indices, clip_masks, sam2_config, sam2_checkpoint, device, apply_postprocessing=True: (
            order.append("full")
            or np.ones((len(frames), frames[0].size[1], frames[0].size[0]), dtype=np.uint8)
        ),
    )

    exit_code = cli.main(
        [
            "run",
            "--experiment",
            "paper/mevis_v1_main",
            "--method",
            "coast_test_no_chunker",
            "--stage",
            "stage2",
            "--run-id",
            "batch_phases",
            "--max-samples",
            "2",
            "--ignore-missing-keys",
        ]
    )

    assert exit_code == 0
    assert order == ["score", "score", "clip", "clip", "full", "full"]


def test_stage2_cache_uses_batch_scoring_for_qframe(tmp_path: Path, monkeypatch) -> None:
    """When scoring_mode='qframe' and scorer has score_samples_batch, the batch path is used."""
    from PIL import Image

    from coast import cli
    from coast.scoring.qframe import QFrameScorer

    data_root = tmp_path / "data"
    meta_dir = data_root / "video_datas" / "mevis" / "valid_u"
    for video, count in {"vid1": 8, "vid2": 9}.items():
        frame_dir = meta_dir / "JPEGImages" / video
        frame_dir.mkdir(parents=True)
        for idx in range(count):
            Image.new("RGB", (6, 4), color=(idx, idx, idx)).save(frame_dir / f"{idx:05d}.jpg")
    (meta_dir / "meta_expressions.json").write_text(
        json.dumps(
            {
                "videos": {
                    "vid1": {
                        "frames": [f"{idx:05d}" for idx in range(8)],
                        "expressions": {"0": {"exp": "the dog jumps and then sits"}},
                    },
                    "vid2": {
                        "frames": [f"{idx:05d}" for idx in range(9)],
                        "expressions": {"0": {"exp": "the cat runs and then stops"}},
                    },
                }
            }
        )
    )
    monkeypatch.setenv("COAST_DATA_ROOT", str(data_root))
    monkeypatch.setenv("COAST_MODEL_ROOT", str(tmp_path / "models"))
    monkeypatch.setenv("COAST_OUTPUT_ROOT", str(tmp_path / "runs"))

    batch_calls: list[int] = []  # records batch sizes
    single_calls: list[str] = []  # records single-sample calls

    class BatchAwareScorer:
        name = "qframe"

        def score_sample_entry(self, *, sample, clauses, frame_indices):
            single_calls.append("single")
            return {clause: {idx: float(idx + 1) for idx in frame_indices} for clause in clauses}

        def score_samples_batch(self, *, samples):
            batch_calls.append(len(samples))
            results = []
            for sample, clauses, frame_indices in samples:
                results.append(
                    {clause: {idx: float(idx + 1) for idx in frame_indices} for clause in clauses}
                )
            return results

    # Mock both the scorer and the segmenter
    monkeypatch.setattr(
        cli,
        "_build_scorer",
        lambda scoring_mode, scores_file, cfg: BatchAwareScorer(),
    )

    class FakeSegmenter:
        def predict_clip_masks(self, frames, text):
            return {
                "masks": np.ones((len(frames), frames[0].size[1], frames[0].size[0]), dtype=np.uint8),
                "prediction_text": f"fake:{text}",
            }

    monkeypatch.setattr(cli, "build_segmenter", lambda cfg: FakeSegmenter())
    monkeypatch.setattr(
        cli,
        "propagate_with_sam2",
        lambda **kwargs: np.ones((8, 4, 6), dtype=np.uint8),
    )

    exit_code = cli.main(
        [
            "run",
            "--experiment",
            "paper/mevis_v1_main",
            "--method",
            "coast_test_no_chunker",
            "--stage",
            "stage2",
            "--run-id",
            "batch_scoring",
            "--max-samples",
            "2",
            "--scoring-mode",
            "qframe",
            "--ignore-missing-keys",
        ]
    )

    assert exit_code == 0
    assert len(batch_calls) > 0, "Batch path should be used for QFrame scorer with score_samples_batch"
    assert not single_calls, "Single-sample path should not be used when batch is available"
    run_dir = tmp_path / "runs" / "paper_mevis_v1_main" / "batch_scoring"
    log_entries = [json.loads(line) for line in (run_dir / "logs" / "run.log").read_text().splitlines() if line.strip()]
    assert any(entry["event"] == "batch_scoring" for entry in log_entries)


def test_stage2_run_returns_nonzero_when_backend_fails(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image

    from coast import cli

    data_root = tmp_path / "data"
    meta_dir = data_root / "video_datas" / "mevis" / "valid_u"
    frame_dir = meta_dir / "JPEGImages" / "vid1"
    frame_dir.mkdir(parents=True)
    for idx in range(8):
        Image.new("RGB", (6, 4)).save(frame_dir / f"{idx:05d}.jpg")
    (meta_dir / "meta_expressions.json").write_text(
        json.dumps(
            {
                "videos": {
                    "vid1": {
                        "frames": [f"{idx:05d}" for idx in range(8)],
                        "expressions": {"0": {"exp": "the dog"}},
                    }
                }
            }
        )
    )
    monkeypatch.setenv("COAST_DATA_ROOT", str(data_root))
    monkeypatch.setenv("COAST_MODEL_ROOT", str(tmp_path / "models"))
    monkeypatch.setenv("COAST_OUTPUT_ROOT", str(tmp_path / "runs"))

    class FailingSegmenter:
        def predict_clip_masks(self, frames, text):
            raise RuntimeError("backend failed")

    monkeypatch.setattr(cli, "build_segmenter", lambda cfg: FailingSegmenter())

    exit_code = cli.main(
        [
            "run",
            "--experiment",
            "paper/mevis_v1_main",
            "--method",
            "coast_test_no_chunker",
            "--stage",
            "stage2",
            "--run-id",
            "stage2_fail",
            "--max-samples",
            "1",
            "--ignore-missing-keys",
        ]
    )

    run_dir = tmp_path / "runs" / "paper_mevis_v1_main" / "stage2_fail"
    summary = json.loads((run_dir / "summary.json").read_text())
    assert exit_code == 1
    assert summary["stage1_completed"] == 1
    assert summary["stage1_failed"] == 0
    assert summary["stage2_completed"] == 0
    assert summary["stage2_failed"] == 1


def test_export_keys_can_filter_to_mask_dict_verified_gt(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    meta_dir = data_root / "video_datas" / "mevis" / "valid_u"
    frame_dir = meta_dir / "JPEGImages" / "vid1"
    frame_dir.mkdir(parents=True)
    (frame_dir / "00000.jpg").write_bytes(b"fake")
    (meta_dir / "meta_expressions.json").write_text(
        json.dumps(
            {
                "videos": {
                    "vid1": {
                        "frames": ["00000"],
                        "expressions": {
                            "0": {"exp": "ready", "anno_id": [7]},
                            "1": {"exp": "missing anno"},
                            "2": {"exp": "missing mask", "anno_id": [8]},
                            "3": {"exp": "empty mask", "anno_id": [9]},
                        },
                    }
                }
            }
        )
    )
    (meta_dir / "mask_dict.json").write_text(json.dumps({"7": [{"size": [2, 2], "counts": [0, 4]}], "9": [None]}))
    out = tmp_path / "keys.txt"
    env = {
        "PYTHONPATH": str(Path.cwd() / "src"),
        "COAST_DATA_ROOT": str(data_root),
        "COAST_MODEL_ROOT": str(tmp_path / "models"),
        "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
    }

    result = run_cli(
        "export-keys",
        "--dataset",
        "mevis",
        "--split",
        "valid_u",
        "--out",
        str(out),
        "--require-gt",
        "--verify-mask-dict",
        cwd=Path.cwd(),
        env=env,
    )

    assert result.returncode == 0, result.stderr
    assert out.read_text().splitlines() == ["mevis/vid1/0"]
    assert json.loads(result.stdout)["count"] == 1


def test_validate_keys_reports_metric_ready_missing_gt_and_unknown(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    meta_dir = data_root / "video_datas" / "mevis" / "valid_u"
    frame_dir = meta_dir / "JPEGImages" / "vid1"
    frame_dir.mkdir(parents=True)
    (frame_dir / "00000.jpg").write_bytes(b"fake")
    (meta_dir / "meta_expressions.json").write_text(
        json.dumps(
            {
                "videos": {
                    "vid1": {
                        "frames": ["00000"],
                        "expressions": {
                            "0": {"exp": "ready", "anno_id": [7]},
                            "1": {"exp": "missing anno"},
                            "2": {"exp": "missing mask", "anno_id": [8]},
                            "3": {"exp": "empty mask", "anno_id": [9]},
                        },
                    }
                }
            }
        )
    )
    (meta_dir / "mask_dict.json").write_text(json.dumps({"7": [{"size": [2, 2], "counts": [0, 4]}], "9": [None]}))
    keys = tmp_path / "keys.txt"
    keys.write_text("mevis/vid1/0\nmevis/vid1/1\nmevis/vid1/2\nmevis/vid1/3\nmevis/unknown/0\n")
    env = {
        "PYTHONPATH": str(Path.cwd() / "src"),
        "COAST_DATA_ROOT": str(data_root),
        "COAST_MODEL_ROOT": str(tmp_path / "models"),
        "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
    }

    result = run_cli(
        "validate-keys",
        "--dataset",
        "mevis",
        "--split",
        "valid_u",
        "--keys",
        str(keys),
        cwd=Path.cwd(),
        env=env,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["total"] == 5
    assert payload["known"] == 4
    assert payload["metric_ready"] == 1
    assert payload["missing_gt"] == 3
    assert payload["unknown"] == 1
