from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class GPUTiming:
    """Per-phase GPU wall-clock time in seconds."""

    scoring_s: float = 0.0
    sa2va_s: float = 0.0
    sam2_s: float = 0.0

    def total_s(self) -> float:
        return self.scoring_s + self.sa2va_s + self.sam2_s

    def total_hours(self) -> float:
        return self.total_s() / 3600.0

    def to_dict(self) -> dict[str, float]:
        return {
            "scoring_gpu_s": self.scoring_s,
            "sa2va_gpu_s": self.sa2va_s,
            "sam2_gpu_s": self.sam2_s,
            "total_gpu_s": self.total_s(),
            "total_gpu_hours": self.total_hours(),
        }


@dataclass
class RunState:
    path: Path
    selected: list[str] = field(default_factory=list)
    completed: list[str] = field(default_factory=list)
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    skips: dict[str, str] = field(default_factory=dict)
    gpu_timing: GPUTiming = field(default_factory=GPUTiming)

    @classmethod
    def load(cls, path: Path) -> "RunState":
        payload = json.loads(path.read_text())
        timing_payload = payload.get("gpu_timing") or {}
        return cls(
            path=path,
            selected=list(payload.get("selected") or []),
            completed=list(payload.get("completed") or []),
            metrics=dict(payload.get("metrics") or {}),
            skips=dict(payload.get("skips") or {}),
            gpu_timing=GPUTiming(
                scoring_s=float(timing_payload.get("scoring_gpu_s", 0)),
                sa2va_s=float(timing_payload.get("sa2va_gpu_s", 0)),
                sam2_s=float(timing_payload.get("sam2_gpu_s", 0)),
            ),
        )

    def _mark_completed(self, key: str) -> None:
        if key not in self.completed:
            self.completed.append(key)

    def record_metric(self, key: str, metric: dict[str, float]) -> None:
        self.metrics[key] = dict(metric)
        self.skips.pop(key, None)
        self._mark_completed(key)

    def record_skip(self, key: str, reason: str) -> None:
        self.skips[key] = reason
        self._mark_completed(key)

    def record_completed(self, key: str) -> None:
        self._mark_completed(key)

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected": self.selected,
            "completed": self.completed,
            "metrics": self.metrics,
            "skips": self.skips,
            "gpu_timing": self.gpu_timing.to_dict(),
        }

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False))


__all__ = ["GPUTiming", "RunState"]
