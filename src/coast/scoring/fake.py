from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FakeScorer:
    """Deterministic lightweight scorer for Stage1 planning and tests."""

    plateau_start: int = 2
    plateau_end_padding: int = 2

    def score_sample(
        self,
        *,
        sample_key: str,
        clauses: list[str],
        frame_count: int,
        frame_indices: list[int],
    ) -> dict[str, dict[int, float]]:
        del sample_key, frame_indices
        start = min(max(0, self.plateau_start), max(0, frame_count - 1))
        end = max(start, frame_count - self.plateau_end_padding)
        return {
            clause: {
                idx: (1.0 if start <= idx <= end else 0.0)
                for idx in range(frame_count)
            }
            for clause in clauses
        }

    def score(self, frame_ids: list[int], text: str) -> list[float]:
        del text
        return [float(idx + 1) / max(1, len(frame_ids)) for idx, _ in enumerate(frame_ids)]
