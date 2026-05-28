"""Baseline mode: uniform frame sampling -> Sa2VA -> SAM2, no two-stage pipeline.

Equivalent to US-TSG random_refvos.py:maybe_run_baseline() frame selection logic.
"""

from __future__ import annotations

from dataclasses import asdict

from coast.config import MethodConfig
from coast.datasets import SampleEntry, sample_key
from coast.methods.mllm_chunker import build_structured_clauses
from coast.methods.stage1 import StageOneResult


def evenly_spaced_indices(start: int, end: int, count: int) -> list[int]:
    """Evenly sample frame indices, matching US-TSG mosaic.py:evenly_spaced_indices."""
    if count <= 0:
        return []
    if count == 1:
        return [start]
    return [int(start + i * (end - start) / (count - 1)) for i in range(count)]


def build_baseline_stage1(
    sample: SampleEntry,
    *,
    method: MethodConfig,
) -> StageOneResult:
    """Generate a StageOneResult for baseline mode: uniform frame sampling only.

    Skips QFrame scoring, window selection, and clip-aware sampling.
    Produces a result compatible with downstream Sa2VA -> SAM2 phases.
    """
    frame_count = len(sample.frame_names)
    selected = evenly_spaced_indices(0, frame_count - 1, method.clip_frame_count)
    clauses = [sample.sentence]

    return StageOneResult(
        sample_key=sample_key(sample),
        clauses=clauses,
        structured_clauses=build_structured_clauses(clauses),
        clause_source="baseline",
        frame_indices=selected,
        scores={},
        candidate_windows=[],
        selected_clip_indices=selected,
        method_config=asdict(method),
    )
