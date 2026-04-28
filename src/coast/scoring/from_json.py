from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class JsonScoreProvider:
    path: Path

    def __post_init__(self) -> None:
        self.payload = json.loads(self.path.read_text())

    def score_sample(
        self,
        *,
        sample_key: str,
        clauses: list[str],
        frame_count: int,
        frame_indices: list[int],
    ) -> dict[str, dict[int, float]]:
        del frame_indices
        sample_scores = self.payload.get(sample_key, {})
        result: dict[str, dict[int, float]] = {}
        for clause in clauses:
            raw_scores = sample_scores.get(clause, {})
            result[clause] = {
                idx: float(raw_scores.get(str(idx), raw_scores.get(idx, 0.0)))
                for idx in range(frame_count)
            }
        return result
