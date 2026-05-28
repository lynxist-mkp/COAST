from __future__ import annotations

import subprocess
from typing import Any

# Empirical GPU memory per frame during batched Long-CLIP inference.
# Measured: 1200 images consumed ~18.3 GB GPU → ~16 MB per image
# (covers fp32 tensor ~600KB + ViT intermediate activations ~15 MB).
_IMAGE_BYTES_PER_FRAME = 16 * 1024 * 1024  # 16 MiB
# Text tokens are negligible compared to image activations.
_TEXT_BYTES_PER_CLAUSE = 4 * 1024  # 4 KiB
# Mosaic increases the effective image size, conservatively assume 2x.
_MOSAIC_OVERHEAD_FACTOR = 1.0

# Known model memory footprints (bytes), conservative upper bounds.
LONGCLIP_MODEL_BYTES = 4 * 1024**3  # ~4 GB ViT-L/14
SAM2_MODEL_BYTES = 6 * 1024**3  # ~6 GB sam2-hiera-large
SA2VA_MODEL_BYTES = 8 * 1024**3  # ~8 GB Sa2VA-Qwen3-VL-4B
REFERDINO_MODEL_BYTES = 6 * 1024**3  # ~6 GB GroundingDINO-SwinB + SAM-Hiera-L
QWEN3VL_4B_MODEL_BYTES = 8 * 1024**3  # ~8 GB Qwen3-VL-4B-Instruct (MLLM chunker)


def get_gpu_free_memory(device_id: int = 0) -> int:
    """Return free GPU memory in bytes for *device_id*.

    Prefers ``torch.cuda.mem_get_info`` (PyTorch ≥ 1.12); falls back to
    parsing ``nvidia-smi``; raises ``RuntimeError`` if no GPU is reachable.
    """
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() > device_id:
            free, _total = torch.cuda.mem_get_info(device_id)
            return int(free)
    except Exception:
        pass

    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={device_id}",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        free_mib = int(raw.strip().splitlines()[-1])
        return free_mib * 1024 * 1024
    except Exception:
        pass

    raise RuntimeError("No GPU available – cannot determine free memory")


def estimate_per_sample_memory(
    frame_count: int,
    clause_count: int,
    mosaic_size: int = 1,
) -> int:
    """Conservative estimate of **additional** GPU memory one sample needs.

    Returns bytes.  The model itself is accounted for separately.
    """
    effective_frames = frame_count
    if mosaic_size > 1:
        effective_frames = int(frame_count * (1 + _MOSAIC_OVERHEAD_FACTOR))
    image_bytes = effective_frames * _IMAGE_BYTES_PER_FRAME
    text_bytes = clause_count * _TEXT_BYTES_PER_CLAUSE
    return image_bytes + text_bytes


def compute_safe_batch_size(
    per_sample_costs: list[int],
    free_bytes: int,
    model_memory_bytes: int = LONGCLIP_MODEL_BYTES,
    safety_factor: float = 0.8,
) -> int:
    """How many samples fit in *safety_factor* × (free − model).

    Always returns at least 1 (the fallback single-sample path).
    """
    available = max(0, int((free_bytes - model_memory_bytes) * safety_factor))
    if not per_sample_costs or available <= 0:
        return 1

    cumulative = 0
    count = 0
    for cost in per_sample_costs:
        if cumulative + cost > available:
            break
        cumulative += cost
        count += 1
    return max(1, min(count, len(per_sample_costs)))


def _torch_memory_report(device_id: int = 0) -> dict[str, Any]:
    """Debug helper – returns a dict with torch CUDA memory stats."""
    import torch

    if not (torch.cuda.is_available() and torch.cuda.device_count() > device_id):
        return {"error": "CUDA unavailable"}
    free, total = torch.cuda.mem_get_info(device_id)
    return {
        "device": torch.cuda.get_device_name(device_id),
        "total_gb": round(total / (1024**3), 2),
        "free_gb": round(free / (1024**3), 2),
        "used_gb": round((total - free) / (1024**3), 2),
        "allocated_gb": round(torch.cuda.memory_allocated(device_id) / (1024**3), 2),
        "reserved_gb": round(torch.cuda.memory_reserved(device_id) / (1024**3), 2),
    }


__all__ = [
    "LONGCLIP_MODEL_BYTES",
    "QWEN3VL_4B_MODEL_BYTES",
    "REFERDINO_MODEL_BYTES",
    "SA2VA_MODEL_BYTES",
    "SAM2_MODEL_BYTES",
    "compute_safe_batch_size",
    "estimate_per_sample_memory",
    "get_gpu_free_memory",
]
