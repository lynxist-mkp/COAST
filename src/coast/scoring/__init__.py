from __future__ import annotations

from typing import Protocol

from coast.scoring.fake import FakeScorer
from coast.scoring.from_json import JsonScoreProvider
from coast.scoring.qframe import QFrameScorer


class FrameScorer(Protocol):
    name: str

    def score(self, frame_ids: list[int], text: str) -> list[float]:
        ...


__all__ = ["FakeScorer", "FrameScorer", "JsonScoreProvider", "QFrameScorer"]
