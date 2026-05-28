from __future__ import annotations

from pathlib import Path

import pytest

from coast.config import ConfigError, load_resolved_config, normalize_data_root


def test_paper_mevis_v1_experiment_resolves_to_61_7_mainline(tmp_path: Path) -> None:
    cfg = load_resolved_config(
        experiment="paper/mevis_v1_main",
        project_root=Path.cwd(),
        env={
            "COAST_DATA_ROOT": str(tmp_path / "data"),
            "COAST_MODEL_ROOT": str(tmp_path / "models"),
            "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
        },
    )

    assert cfg.method.name == "coast_paper61_7"
    assert cfg.dataset.name == "mevis"
    assert cfg.dataset.split == "valid_u"
    assert cfg.dataset.keys_file == "keys/mevis_v1.txt"
    assert cfg.method.frame_scorer == "qframe"
    assert cfg.method.qframe_interp is True
    assert cfg.method.qframe_use_gumbel is False
    assert cfg.method.window_select == "window_topk"
    assert cfg.method.clip_sampling == "score"
    assert cfg.method.clip_sampling_min_gap == 2
    assert cfg.method.use_mllm_chunker is True
    assert cfg.method.mllm_chunker_model_key == "qwen3_vl_4b_instruct"
    assert cfg.method.mllm_chunker_batch_size == 1
    assert cfg.method.mllm_chunker_fallback_to_rule is True
    assert cfg.method.mllm_chunker_generation_kwargs["max_new_tokens"] == 256
    assert cfg.backend.name == "sa2va"
    assert cfg.backend.sam2.enabled is True
    assert cfg.models["qwen3_vl_4b_instruct"].path.endswith("Qwen/Qwen3-VL-4B-Instruct")
    assert cfg.runtime.eval_metrics is True
    assert cfg.runtime.resume is True
    assert cfg.runtime.export_visualization is False


def test_mevis_paper_key_files_have_expected_counts() -> None:
    root = Path.cwd() / "keys"
    v1 = [line for line in (root / "mevis_v1.txt").read_text().splitlines() if line.strip()]
    v2 = [line for line in (root / "mevis_v2.txt").read_text().splitlines() if line.strip()]

    assert len(v1) == 793
    assert len(set(v1)) == 793
    assert len(v2) == 869
    assert len(set(v2)) == 869
    assert set(v1).issubset(set(v2))


def test_invalid_split_alias_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Unsupported split"):
        load_resolved_config(
            method="coast_paper61_7",
            dataset="davis17",
            split="valid_u",
            project_root=Path.cwd(),
            env={
                "COAST_DATA_ROOT": str(tmp_path / "data"),
                "COAST_MODEL_ROOT": str(tmp_path / "models"),
                "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
            },
        )


def test_local_absolute_paths_are_not_required_for_dry_run(tmp_path: Path) -> None:
    cfg = load_resolved_config(
        method="coast_paper61_7",
        dataset="mevis",
        split="valid_u",
        project_root=Path.cwd(),
        env={
            "COAST_DATA_ROOT": str(tmp_path / "data"),
            "COAST_MODEL_ROOT": str(tmp_path / "models"),
            "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
        },
    )

    assert str(tmp_path / "data") in cfg.paths.data_root
    assert cfg.paths.output_root == str(tmp_path / "runs")


def test_data_root_accepts_video_datas_directory(tmp_path: Path) -> None:
    data_root = tmp_path / "momentSegSa2Va" / "data"
    video_datas = data_root / "video_datas"

    assert normalize_data_root(str(video_datas)) == str(data_root)

    cfg = load_resolved_config(
        method="coast_paper61_7",
        dataset="mevis",
        split="valid_u",
        project_root=Path.cwd(),
        env={
            "COAST_DATA_ROOT": str(video_datas),
            "COAST_MODEL_ROOT": str(tmp_path / "models"),
            "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
        },
    )

    assert cfg.paths.data_root == str(data_root)


def test_lisa_backend_resolves_runtime_and_worker_defaults(tmp_path: Path) -> None:
    cfg = load_resolved_config(
        backend="lisa",
        project_root=Path.cwd(),
        env={
            "COAST_DATA_ROOT": str(tmp_path / "data"),
            "COAST_MODEL_ROOT": str(tmp_path / "models"),
            "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
        },
    )

    assert cfg.backend.name == "lisa"
    assert cfg.backend.stage2 == "lisa"
    assert cfg.backend.repo_root.endswith("LISA")
    assert cfg.backend.predictor_script.endswith("tools/predict_clip_worker.py")
    assert cfg.backend.python.endswith(".venv/bin/python")
    assert cfg.backend.precision == "bf16"
    assert cfg.backend.worker_enabled is True
    assert cfg.backend.worker_max_requests == 128
    assert cfg.runtime.stage2_parallel_workers == 0


def test_referdino_backend_resolves_runtime_defaults(tmp_path: Path) -> None:
    cfg = load_resolved_config(
        backend="referdino",
        project_root=Path.cwd(),
        env={
            "COAST_DATA_ROOT": str(tmp_path / "data"),
            "COAST_MODEL_ROOT": str(tmp_path / "models"),
            "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
        },
    )

    assert cfg.backend.name == "referdino"
    assert cfg.backend.stage2 == "referdino"
    assert cfg.backend.repo_root.endswith("ReferDINO")
    assert cfg.backend.predictor_script.endswith("tools/predict_clip.py")
    assert cfg.backend.python.endswith(".venv/bin/python")
    assert cfg.backend.enable_amp is False
    assert cfg.backend.config_path == ""
    assert cfg.backend.checkpoint == ""
