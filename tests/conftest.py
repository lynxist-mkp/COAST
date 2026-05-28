from __future__ import annotations

import pytest
from pathlib import Path

from coast.datasets import SampleEntry


@pytest.fixture
def make_sample():
    """Factory fixture for creating test SampleEntry objects."""

    def _make(frame_count: int = 8, sentence: str = "the dog jumps and then sits") -> SampleEntry:
        return SampleEntry(
            dataset="mevis",
            video="vid1",
            exp_id="0",
            sentence=sentence,
            frame_dir=Path("/tmp/frames"),
            frame_names=[f"{idx:05d}" for idx in range(frame_count)],
            anno_ids=[1],
        )

    return _make
