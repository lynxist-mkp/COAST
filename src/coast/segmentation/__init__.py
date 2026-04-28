from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class Segmenter(Protocol):
    name: str

    def predict(self, frame_paths: list[str], text: str) -> object:
        ...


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


__all__ = ["BackendSpec", "SUPPORTED_BACKENDS", "Segmenter"]
