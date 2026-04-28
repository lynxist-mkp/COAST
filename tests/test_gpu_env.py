from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from coast.env import flash_attn
from coast.env.flash_attn import FlashAttnWheel, build_flash_attn_wheel
from coast.env.gpu import check_gpu_runtime


def test_pyproject_uses_architecture_neutral_gpu_extra() -> None:
    payload = tomllib.loads(Path("pyproject.toml").read_text())
    optional = payload["project"]["optional-dependencies"]

    assert "gpu" in optional
    assert "torch-cu128" not in optional
    assert "flash-attn" not in optional
    assert "torch>=2.7,<2.9" in optional["gpu"]
    assert "torchvision>=0.22,<0.24" in optional["gpu"]
    assert "ftfy>=6.3" in optional["gpu"]
    assert "transformers>=4.56,<5" in optional["gpu"]
    assert "qwen-vl-utils>=0.0.11" in optional["gpu"]
    assert "hydra-core>=1.3" in optional["gpu"]
    assert "omegaconf>=2.3" in optional["gpu"]
    assert "setuptools<81" in optional["gpu"]
    assert "vllm>=0.10,<0.11" in optional["gpu"]
    assert "https://download.pytorch.org" not in Path("pyproject.toml").read_text()


def test_flash_attn_wheel_url_matches_official_release_pattern() -> None:
    wheel = build_flash_attn_wheel(
        flash_attn_version="2.8.3",
        torch_version="2.9.1+cu129",
        torch_cuda="12.9",
        cxx11_abi=True,
        python_tag="cp311",
        platform_tag="linux_x86_64",
    )

    assert wheel == FlashAttnWheel(
        version="2.8.3",
        filename="flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp311-cp311-linux_x86_64.whl",
        url=(
            "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/"
            "flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"
        ),
    )


def test_gpu_runtime_check_reports_missing_packages() -> None:
    def missing_import(name: str):
        raise ModuleNotFoundError(name)

    report = check_gpu_runtime(import_module=missing_import, nvidia_smi=lambda: "")

    assert report.ok is False
    assert any("torch: missing" in issue for issue in report.issues)
    assert any("vllm: missing" in issue for issue in report.issues)
    assert any("flash_attn: missing" in issue for issue in report.issues)
    assert "UV_TORCH_BACKEND=auto scripts/env/sync_gpu.sh" in report.recommendation


def test_sync_gpu_dry_run_prints_uv_torch_backend_auto() -> None:
    result = subprocess.run(
        ["bash", "scripts/env/sync_gpu.sh", "--dry-run"],
        cwd=Path.cwd(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "UV_CACHE_DIR=" in result.stdout
    assert "uv sync --group dev" in result.stdout
    assert "--torch-backend=auto" in result.stdout
    assert "torch>=2.7,<2.9" in result.stdout
    assert "ftfy>=6.3" in result.stdout
    assert "transformers>=4.56,<5" in result.stdout
    assert "qwen-vl-utils>=0.0.11" in result.stdout
    assert "hydra-core>=1.3" in result.stdout
    assert "omegaconf>=2.3" in result.stdout
    assert "setuptools<81" in result.stdout
    assert "vllm>=0.10,<0.11" in result.stdout
    assert "install_flash_attn_prebuilt.py" in result.stdout


def test_flash_attn_installer_dry_run_does_not_install() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "scripts/env/install_flash_attn_prebuilt.py",
            "--dry-run",
            "--torch-version",
            "2.9.1+cu129",
            "--torch-cuda",
            "12.9",
            "--cxx11-abi",
            "TRUE",
            "--python-tag",
            "cp311",
            "--platform-tag",
            "linux_x86_64",
        ],
        cwd=Path.cwd(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp311-cp311-linux_x86_64.whl" in result.stdout
    assert "uv pip install" in result.stdout


def test_flash_attn_installer_refuses_missing_prebuilt_wheel(monkeypatch: pytest.MonkeyPatch) -> None:
    install_calls: list[str] = []
    monkeypatch.setattr(flash_attn, "wheel_exists", lambda url: False)
    monkeypatch.setattr(
        flash_attn,
        "install_wheel",
        lambda url, dry_run: install_calls.append(url) or 0,
    )

    status = flash_attn.main(
        [
            "--torch-version",
            "2.9.1+cu129",
            "--torch-cuda",
            "12.9",
            "--cxx11-abi",
            "TRUE",
            "--python-tag",
            "cp311",
            "--platform-tag",
            "linux_x86_64",
        ]
    )

    assert status == 2
    assert install_calls == []


def test_doctor_strict_gpu_fails_when_torch_is_missing(tmp_path: Path) -> None:
    env = {
        "PYTHONPATH": str(Path.cwd() / "src"),
        "COAST_DATA_ROOT": str(tmp_path / "data"),
        "COAST_MODEL_ROOT": str(tmp_path / "models"),
        "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
        "COAST_DOCTOR_FORCE_MISSING": "torch,vllm,flash_attn",
    }

    result = subprocess.run(
        [sys.executable, "-m", "coast.cli", "doctor", "--strict-gpu"],
        cwd=Path.cwd(),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    assert result.returncode == 2
    assert "strict_gpu: failed" in result.stdout
    assert "torch: missing" in result.stdout
    assert "UV_TORCH_BACKEND=auto scripts/env/sync_gpu.sh" in result.stdout
