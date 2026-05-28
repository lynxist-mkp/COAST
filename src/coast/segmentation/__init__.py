from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np


class Segmenter(Protocol):
    name: str

    def predict_clip_masks(self, frames: list[Any], text: str) -> dict[str, Any]:
        ...


@dataclass(frozen=True)
class StageTwoResult:
    sample_key: str
    backend: str
    backend_runtime_mode: str
    stage1_artifact: str
    clip_indices: list[int]
    clip_mask_path: str
    full_mask_path: str | None
    prediction_text: str
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_key": self.sample_key,
            "backend": self.backend,
            "backend_runtime_mode": self.backend_runtime_mode,
            "stage1_artifact": self.stage1_artifact,
            "clip_indices": self.clip_indices,
            "clip_mask_path": self.clip_mask_path,
            "full_mask_path": self.full_mask_path,
            "prediction_text": self.prediction_text,
            "warnings": self.warnings,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "StageTwoResult":
        return cls(
            sample_key=str(payload["sample_key"]),
            backend=str(payload["backend"]),
            backend_runtime_mode=str(payload.get("backend_runtime_mode") or ""),
            stage1_artifact=str(payload["stage1_artifact"]),
            clip_indices=[int(item) for item in payload.get("clip_indices", [])],
            clip_mask_path=str(payload["clip_mask_path"]),
            full_mask_path=(str(payload["full_mask_path"]) if payload.get("full_mask_path") is not None else None),
            prediction_text=str(payload.get("prediction_text") or ""),
            warnings=[str(item) for item in payload.get("warnings", [])],
        )

    def write_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False))


def sample_artifact_dir_name(key: str) -> str:
    return key.replace("/", "__")


def normalize_masks_array(raw_masks: Any) -> np.ndarray | None:
    if raw_masks is None:
        return None
    if hasattr(raw_masks, "detach") and hasattr(raw_masks, "cpu"):
        raw_masks = raw_masks.detach().cpu().numpy()
    masks = np.array(raw_masks)
    if masks.size == 0:
        return None
    if masks.ndim == 4:
        masks = masks[:, 0]
    elif masks.ndim == 2:
        masks = masks[None, ...]
    if masks.ndim != 3:
        return None
    return (masks > 0).astype(np.uint8)


@dataclass
class BackendSpec:
    name: str
    requires_sam2: bool = True


SUPPORTED_BACKENDS = {
    "sa2va": BackendSpec("sa2va"),
    "mllm-sam2": BackendSpec("mllm-sam2"),
    "lisa": BackendSpec("lisa"),
    "referdino": BackendSpec("referdino"),
    "sam3lite": BackendSpec("sam3lite", requires_sam2=False),
}


__all__ = [
    "BackendSpec",
    "SUPPORTED_BACKENDS",
    "Segmenter",
    "StageTwoResult",
    "normalize_masks_array",
    "sample_artifact_dir_name",
]
