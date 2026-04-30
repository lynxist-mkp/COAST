from __future__ import annotations

import subprocess
import sys
import tomllib
import os
from types import SimpleNamespace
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
    assert any("nvidia_smi: no gpu reported" in issue for issue in report.issues)
    for package_name in (
        "torch",
        "torchvision",
        "vllm",
        "flash_attn",
        "ftfy",
        "pillow",
        "setuptools",
        "transformers",
        "qwen_vl_utils",
        "hydra",
        "omegaconf",
    ):
        assert any(f"{package_name}: missing" in issue for issue in report.issues)
    assert "UV_TORCH_BACKEND=auto scripts/env/sync_gpu.sh" in report.recommendation


def test_gpu_runtime_check_marks_nvidia_smi_unavailable() -> None:
    def import_module(name: str):
        raise ModuleNotFoundError(name)

    def broken_nvidia_smi() -> str:
        raise FileNotFoundError("nvidia-smi")

    report = check_gpu_runtime(import_module=import_module, nvidia_smi=broken_nvidia_smi)

    assert report.ok is False
    assert any(issue == "nvidia_smi: unavailable" for issue in report.issues)
    assert any(detail.startswith("nvidia_smi_error: ") for detail in report.details)


def test_gpu_runtime_check_rejects_cpu_only_torch() -> None:
    fake_torch = SimpleNamespace(
        __version__="2.8.0",
        version=SimpleNamespace(cuda=None),
        cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
    )
    fake_modules = {
        "torch": fake_torch,
        "torchvision": SimpleNamespace(__version__="0.23.0"),
        "vllm": SimpleNamespace(__version__="0.10.0"),
        "flash_attn": SimpleNamespace(__version__="2.8.3"),
        "ftfy": SimpleNamespace(__version__="6.3.0"),
        "PIL": SimpleNamespace(__version__="11.0.0"),
        "setuptools": SimpleNamespace(__version__="80.9.0"),
        "transformers": SimpleNamespace(__version__="4.57.0"),
        "qwen_vl_utils": SimpleNamespace(__version__="0.0.11"),
        "hydra": SimpleNamespace(__version__="1.3.2"),
        "omegaconf": SimpleNamespace(__version__="2.3.0"),
    }

    def import_module(name: str):
        return fake_modules[name]

    report = check_gpu_runtime(import_module=import_module, nvidia_smi=lambda: "Fake GPU, 12.0, 0000")

    assert report.ok is False
    assert any(issue == "torch_cuda: cpu-build" for issue in report.issues)
    assert any(detail == "torch: 2.8.0" for detail in report.details)


def test_gpu_runtime_check_accepts_full_gpu_stack() -> None:
    fake_torch = SimpleNamespace(
        __version__="2.8.0",
        version=SimpleNamespace(cuda="12.8"),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_name=lambda index: "Fake GPU",
        ),
    )
    fake_modules = {
        "torch": fake_torch,
        "torchvision": SimpleNamespace(__version__="0.23.0"),
        "vllm": SimpleNamespace(__version__="0.10.0"),
        "flash_attn": SimpleNamespace(__version__="2.8.3"),
        "ftfy": SimpleNamespace(__version__="6.3.0"),
        "PIL": SimpleNamespace(__version__="11.0.0"),
        "setuptools": SimpleNamespace(__version__="80.9.0"),
        "transformers": SimpleNamespace(__version__="4.57.0"),
        "qwen_vl_utils": SimpleNamespace(__version__="0.0.11"),
        "hydra": SimpleNamespace(__version__="1.3.2"),
        "omegaconf": SimpleNamespace(__version__="2.3.0"),
    }

    def import_module(name: str):
        return fake_modules[name]

    report = check_gpu_runtime(import_module=import_module, nvidia_smi=lambda: "Fake GPU, 12.8, 0000")

    assert report.ok is True
    assert any(detail == "gpu: Fake GPU" for detail in report.details)
    assert any(detail == "pillow: 11.0.0" for detail in report.details)


def test_gpu_runtime_check_reports_torch_cuda_unavailable_when_build_has_cuda() -> None:
    fake_torch = SimpleNamespace(
        __version__="2.8.0",
        version=SimpleNamespace(cuda="12.8"),
        cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
    )
    fake_modules = {
        "torch": fake_torch,
        "torchvision": SimpleNamespace(__version__="0.23.0"),
        "vllm": SimpleNamespace(__version__="0.10.0"),
        "flash_attn": SimpleNamespace(__version__="2.8.3"),
        "ftfy": SimpleNamespace(__version__="6.3.0"),
        "PIL": SimpleNamespace(__version__="11.0.0"),
        "setuptools": SimpleNamespace(__version__="80.9.0"),
        "transformers": SimpleNamespace(__version__="4.57.0"),
        "qwen_vl_utils": SimpleNamespace(__version__="0.0.11"),
        "hydra": SimpleNamespace(__version__="1.3.2"),
        "omegaconf": SimpleNamespace(__version__="2.3.0"),
    }

    def import_module(name: str):
        return fake_modules[name]

    report = check_gpu_runtime(import_module=import_module, nvidia_smi=lambda: "Fake GPU, 12.8, 0000")

    assert report.ok is False
    assert any(issue == "torch_cuda: unavailable" for issue in report.issues)


def test_gpu_runtime_check_warns_on_low_cuda_for_rtx_5090() -> None:
    fake_torch = SimpleNamespace(
        __version__="2.8.0",
        version=SimpleNamespace(cuda="12.7"),
        cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1, get_device_name=lambda index: "RTX 5090"),
    )
    fake_modules = {
        "torch": fake_torch,
        "torchvision": SimpleNamespace(__version__="0.23.0"),
        "vllm": SimpleNamespace(__version__="0.10.0"),
        "flash_attn": SimpleNamespace(__version__="2.8.3"),
        "ftfy": SimpleNamespace(__version__="6.3.0"),
        "PIL": SimpleNamespace(__version__="11.0.0"),
        "setuptools": SimpleNamespace(__version__="80.9.0"),
        "transformers": SimpleNamespace(__version__="4.57.0"),
        "qwen_vl_utils": SimpleNamespace(__version__="0.0.11"),
        "hydra": SimpleNamespace(__version__="1.3.2"),
        "omegaconf": SimpleNamespace(__version__="2.3.0"),
    }

    def import_module(name: str):
        return fake_modules[name]

    report = check_gpu_runtime(import_module=import_module, nvidia_smi=lambda: "RTX 5090, 12.0, 0000")

    assert report.ok is False
    assert any("RTX 5090" in issue for issue in report.issues)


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
    assert "/mnt/csip-500/share/fuyijun/.uv-cache" in result.stdout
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
        "COAST_DOCTOR_FORCE_MISSING": "torch,torchvision,vllm,flash_attn,ftfy,PIL,setuptools,transformers,qwen_vl_utils,hydra,omegaconf",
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
    assert "strict_gpu_issue: torchvision: missing" in result.stdout
    assert "strict_gpu_issue: pillow: missing" in result.stdout
    assert "UV_TORCH_BACKEND=auto scripts/env/sync_gpu.sh" in result.stdout


def test_doctor_strict_gpu_succeeds_with_stubbed_gpu_runtime(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    nvidia_smi = bin_dir / "nvidia-smi"
    nvidia_smi.write_text("#!/bin/sh\necho 'Fake GPU, 12.8, 0000'\n")
    nvidia_smi.chmod(0o755)

    stub_root = tmp_path / "stubs"
    for package_name, body in {
        "torch": (
            "__version__ = '2.8.0'\n"
            "class _Cuda:\n"
            "    @staticmethod\n"
            "    def is_available():\n"
            "        return True\n"
            "    @staticmethod\n"
            "    def device_count():\n"
            "        return 1\n"
            "    @staticmethod\n"
            "    def get_device_name(index):\n"
            "        return 'Fake GPU'\n"
            "cuda = _Cuda()\n"
            "class _Version:\n"
            "    cuda = '12.8'\n"
            "version = _Version()\n"
        ),
        "torchvision": "__version__ = '0.23.0'\n",
        "vllm": "__version__ = '0.10.0'\n",
        "flash_attn": "__version__ = '2.8.3'\n",
        "ftfy": "__version__ = '6.3.0'\n",
        "PIL": (
            "__version__ = '11.0.0'\n"
            "class _FakeImage:\n"
            "    def resize(self, size, resample=None):\n"
            "        return self\n"
            "class _ImageAPI:\n"
            "    NEAREST = 0\n"
            "    @staticmethod\n"
            "    def fromarray(array):\n"
            "        return _FakeImage()\n"
            "    @staticmethod\n"
            "    def open(path):\n"
            "        return _FakeImage()\n"
            "    @staticmethod\n"
            "    def new(mode, size, color=None):\n"
            "        return _FakeImage()\n"
            "Image = _ImageAPI()\n"
        ),
        "setuptools": "__version__ = '80.9.0'\n",
        "transformers": "__version__ = '4.57.0'\n",
        "qwen_vl_utils": "__version__ = '0.0.11'\n",
        "hydra": "__version__ = '1.3.2'\n",
        "omegaconf": "__version__ = '2.3.0'\n",
    }.items():
        package_dir = stub_root / package_name
        package_dir.mkdir(parents=True)
        (package_dir / "__init__.py").write_text(body)

    env = {
        "PYTHONPATH": f"{stub_root}:{Path.cwd() / 'src'}",
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "COAST_DATA_ROOT": str(tmp_path / "data"),
        "COAST_MODEL_ROOT": str(tmp_path / "models"),
        "COAST_OUTPUT_ROOT": str(tmp_path / "runs"),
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

    assert result.returncode == 0, result.stderr
    assert "strict_gpu: ok" in result.stdout
    assert "strict_gpu_issue:" not in result.stdout
    assert "strict_gpu_detail: gpu: Fake GPU" in result.stdout
