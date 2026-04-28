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
            issues.append("nvidia_smi: no NVIDIA GPU reported")
    except Exception as exc:
        issues.append(f"nvidia_smi: unavailable ({exc})")
        smi_output = ""

    try:
        torch = _import_package("torch", import_module)
        details.append(f"torch: {torch.__version__}")
        cuda_version = getattr(torch.version, "cuda", None)
        if cuda_version:
            details.append(f"torch_cuda: {cuda_version}")
            if parse(str(cuda_version)) < parse("12.8") and "12.0" in smi_output:
                issues.append("torch_cuda: CUDA backend must be >=12.8 for RTX 5090 / compute capability 12.0")
        else:
            issues.append("torch: installed build has no CUDA runtime")
        cuda_available = bool(torch.cuda.is_available())
        details.append(f"cuda_available: {cuda_available}")
        if not cuda_available:
            issues.append("torch.cuda: unavailable")
        elif torch.cuda.device_count() > 0:
            details.append(f"gpu: {torch.cuda.get_device_name(0)}")
    except Exception as exc:
        issues.append(f"torch: missing ({exc})")

    for package_name in ("vllm", "flash_attn", "transformers", "qwen_vl_utils", "hydra", "omegaconf"):
        try:
            module = _import_package(package_name, import_module)
            version = getattr(module, "__version__", "available")
            details.append(f"{package_name}: {version}")
        except Exception as exc:
            issues.append(f"{package_name}: missing ({exc})")

    return GpuRuntimeReport(ok=not issues, issues=issues, details=details)


__all__ = ["GpuRuntimeReport", "check_gpu_runtime"]
