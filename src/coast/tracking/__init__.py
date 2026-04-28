from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RunState:
    path: Path
    selected: list[str] = field(default_factory=list)
    completed: list[str] = field(default_factory=list)
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    skips: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "RunState":
        payload = json.loads(path.read_text())
        return cls(
            path=path,
            selected=list(payload.get("selected") or []),
            completed=list(payload.get("completed") or []),
            metrics=dict(payload.get("metrics") or {}),
            skips=dict(payload.get("skips") or {}),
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
        }

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False))


__all__ = ["RunState"]
