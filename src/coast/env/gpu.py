from __future__ import annotations

import importlib
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from packaging.version import parse
from typing import Any


@dataclass(frozen=True)
class GpuRuntimeReport:
    ok: bool
    issues: list[str]
    details: list[str]
    recommendation: str = "UV_TORCH_BACKEND=auto scripts/env/sync_gpu.sh"


@dataclass(frozen=True)
class _ImportCheck:
    label: str
    import_name: str


_OPTIONAL_IMPORTS: tuple[_ImportCheck, ...] = (
    _ImportCheck(label="torchvision", import_name="torchvision"),
    _ImportCheck(label="vllm", import_name="vllm"),
    _ImportCheck(label="flash_attn", import_name="flash_attn"),
    _ImportCheck(label="ftfy", import_name="ftfy"),
    _ImportCheck(label="pillow", import_name="PIL"),
    _ImportCheck(label="setuptools", import_name="setuptools"),
    _ImportCheck(label="transformers", import_name="transformers"),
    _ImportCheck(label="qwen_vl_utils", import_name="qwen_vl_utils"),
    _ImportCheck(label="hydra", import_name="hydra"),
    _ImportCheck(label="omegaconf", import_name="omegaconf"),
)


def _default_nvidia_smi() -> str:
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
        text=True,
        stderr=subprocess.STDOUT,
        timeout=10,
    )


def _forced_missing() -> set[str]:
    import os

    raw = os.environ.get("COAST_DOCTOR_FORCE_MISSING", "")
    return {item.strip() for item in raw.split(",") if item.strip()}


def _import_package(name: str, import_module: Callable[[str], Any]) -> Any:
    if name in _forced_missing():
        raise ModuleNotFoundError(name)
    return import_module(name)


def _package_version(module: Any) -> str:
    version = getattr(module, "__version__", None)
    return str(version) if version is not None else "available"


def check_gpu_runtime(
    *,
    import_module: Callable[[str], Any] = importlib.import_module,
    nvidia_smi: Callable[[], str] = _default_nvidia_smi,
) -> GpuRuntimeReport:
    issues: list[str] = []
    details: list[str] = []
    try:
        smi_output = nvidia_smi().strip()
        if smi_output:
            details.append(f"nvidia_smi: {smi_output.splitlines()[0]}")
        else:
            issues.append("nvidia_smi: no gpu reported")
    except Exception as exc:
        issues.append("nvidia_smi: unavailable")
        details.append(f"nvidia_smi_error: {exc}")
        smi_output = ""

    try:
        torch = _import_package("torch", import_module)
        details.append(f"torch: {_package_version(torch)}")
        cuda_version = getattr(torch.version, "cuda", None)
        if cuda_version:
            details.append(f"torch_cuda: {cuda_version}")
            if parse(str(cuda_version)) < parse("12.8") and "12.0" in smi_output:
                issues.append("torch_cuda: CUDA backend must be >=12.8 for RTX 5090 / compute capability 12.0")
        else:
            issues.append("torch_cuda: cpu-build")
        cuda_available = bool(torch.cuda.is_available())
        details.append(f"cuda_available: {cuda_available}")
        if not cuda_available:
            if cuda_version:
                issues.append("torch_cuda: unavailable")
        elif torch.cuda.device_count() > 0:
            details.append(f"gpu: {torch.cuda.get_device_name(0)}")
    except Exception as exc:
        issues.append("torch: missing")
        details.append(f"torch_error: {exc}")

    for package in _OPTIONAL_IMPORTS:
        try:
            module = _import_package(package.import_name, import_module)
            details.append(f"{package.label}: {_package_version(module)}")
        except Exception as exc:
            issues.append(f"{package.label}: missing")
            details.append(f"{package.label}_error: {exc}")

    return GpuRuntimeReport(ok=not issues, issues=issues, details=details)


__all__ = ["GpuRuntimeReport", "check_gpu_runtime"]
