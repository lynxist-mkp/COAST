from __future__ import annotations

from pathlib import Path

from coast.config import load_resolved_config
from coast.models import validate_model_registry


def test_model_registry_resolves_modelscope_relative_paths(tmp_path: Path) -> None:
    cfg = load_resolved_config(
        experiment="paper/mevis_v1_main",
        project_root=Path.cwd(),
        env={
            "COAST_DATA_ROOT": str(tmp_path / "data"),
            "COAST_MODEL_ROOT": str(tmp_path / "AI-ModelScope"),
            "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
        },
    )

    assert cfg.models["sa2va_qwen3_vl_4b"].path == str(
        tmp_path / "AI-ModelScope" / "ByteDance" / "Sa2VA-Qwen3-VL-4B"
    )
    assert cfg.models["longclip_l"].files == ["longclip-L.pt"]
    assert cfg.models["sam_vit_h"].path.endswith("facebook")
    assert cfg.models["sam_vit_h"].files == ["sam_vit_h_4b8939.pth"]


def test_model_registry_validation_reports_missing_required_files(tmp_path: Path) -> None:
    cfg = load_resolved_config(
        method="coast_paper61_7",
        dataset="mevis",
        split="valid_u",
        project_root=Path.cwd(),
        env={
            "COAST_DATA_ROOT": str(tmp_path / "data"),
            "COAST_MODEL_ROOT": str(tmp_path / "AI-ModelScope"),
            "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
        },
    )

    results = validate_model_registry(cfg.models)

    assert results["sa2va_qwen3_vl_4b"].ok is False
    assert "config.json" in results["sa2va_qwen3_vl_4b"].missing
