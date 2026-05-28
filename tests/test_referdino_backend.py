from __future__ import annotations

from pathlib import Path

import pytest

from coast.config import load_resolved_config


def _env(tmp_path: Path) -> dict[str, str]:
    return {
        "COAST_DATA_ROOT": str(tmp_path / "data"),
        "COAST_MODEL_ROOT": str(tmp_path / "models"),
        "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
    }


def _prepare_fake_referdino_repo(tmp_path: Path) -> Path:
    (tmp_path / "models").mkdir(exist_ok=True)
    repo_root = tmp_path / "ReferDINO"
    (repo_root / ".venv" / "bin").mkdir(parents=True, exist_ok=True)
    (repo_root / ".venv" / "bin" / "python").write_text("")
    (repo_root / "tools").mkdir(parents=True, exist_ok=True)
    (repo_root / "tools" / "predict_clip.py").write_text("print('stub')\n")
    (repo_root / "configs").mkdir(parents=True, exist_ok=True)
    (repo_root / "configs" / "mevis_swinb.yaml").write_text("dataset_name:\n  value: mevis\n")
    (repo_root / "ckpt").mkdir(parents=True, exist_ok=True)
    (repo_root / "ckpt" / "ryt_mevis_swinb.pth").write_bytes(b"")
    return repo_root


def test_validate_referdino_backend_reports_runtime_mode(tmp_path: Path, monkeypatch) -> None:
    from coast.segmentation.backends import referdino

    _prepare_fake_referdino_repo(tmp_path)
    cfg = load_resolved_config(backend="referdino", project_root=Path.cwd(), env=_env(tmp_path))
    monkeypatch.setattr(referdino, "detect_referdino_runtime", lambda *_args, **_kwargs: referdino.ReferDINORuntimeStatus(
        mode="pytorch_fallback",
        detail="extension unavailable",
        extension_import_error="abi mismatch",
    ))

    report = referdino.validate_referdino_backend(cfg)

    assert report.runtime.mode == "pytorch_fallback"
    assert "abi mismatch" in str(report.runtime.extension_import_error)


def test_validate_referdino_backend_fails_when_runtime_is_broken(tmp_path: Path, monkeypatch) -> None:
    from coast.segmentation.backends import referdino

    _prepare_fake_referdino_repo(tmp_path)
    cfg = load_resolved_config(backend="referdino", project_root=Path.cwd(), env=_env(tmp_path))
    monkeypatch.setattr(referdino, "detect_referdino_runtime", lambda *_args, **_kwargs: referdino.ReferDINORuntimeStatus(
        mode="broken",
        detail="predictor import failed",
        extension_import_error="boom",
    ))

    with pytest.raises(RuntimeError, match="predictor import failed"):
        referdino.validate_referdino_backend(cfg)


def test_run_predictor_subprocess_classifies_signal_failure(tmp_path: Path) -> None:
    from coast.segmentation.backends.common import PredictorSubprocessError, run_predictor_subprocess

    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    script = repo_root / "predict.py"
    script.write_text("import os, signal; os.kill(os.getpid(), signal.SIGSEGV)\n")

    with pytest.raises(PredictorSubprocessError, match="segfault"):
        run_predictor_subprocess(
            python=Path("/usr/bin/python3"),
            predictor_script=script,
            repo_root=repo_root,
            command_args=[],
            env={},
        )
