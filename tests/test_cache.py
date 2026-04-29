from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from coast.cache import CacheManager, qframe_fingerprint, stage1_fingerprint
from coast.config import MethodConfig
from coast.datasets import SampleEntry
from coast.methods.chunking import chunk_expression
from coast.methods.mosaic import select_sampled_positions


def _sample() -> SampleEntry:
    return SampleEntry(
        dataset="mevis",
        video="vid1",
        exp_id="0",
        sentence="the dog jumps and then sits",
        frame_dir=Path("/frames"),
        frame_names=[f"{idx:05d}" for idx in range(8)],
        anno_ids=[1],
    )


def test_cache_fingerprints_keep_scores_reusable_when_sampling_changes(tmp_path: Path) -> None:
    sample = _sample()
    method = MethodConfig()
    clauses = chunk_expression(sample.sentence, force_single_clause=method.force_single_clause)
    frame_indices = select_sampled_positions(len(sample.frame_names), method.tsg_stride, method.tsg_max_samples)

    qframe_fp = qframe_fingerprint(
        sample=sample,
        clauses=clauses,
        frame_indices=frame_indices,
        method=method,
        scoring_mode="qframe",
        scorer_identity={"checkpoint": "/models/longclip-L.pt", "mtime_ns": 1},
    )
    changed_method = replace(method, clip_sampling="uniform")
    changed_qframe_fp = qframe_fingerprint(
        sample=sample,
        clauses=clauses,
        frame_indices=frame_indices,
        method=changed_method,
        scoring_mode="qframe",
        scorer_identity={"checkpoint": "/models/longclip-L.pt", "mtime_ns": 1},
    )

    assert changed_qframe_fp == qframe_fp
    assert stage1_fingerprint(qframe_fp, method) != stage1_fingerprint(qframe_fp, changed_method)

    cache = CacheManager(tmp_path)
    path = cache.json_path("qframe_scores", qframe_fp)
    assert path.parent.name == "qframe_scores"
    assert path.name == f"{qframe_fp}.json"


def test_model_identity_changes_mask_cache_fingerprint(tmp_path: Path) -> None:
    cache = CacheManager(tmp_path)

    old = cache.fingerprint({"stage1": "abc", "model": {"path": "/models/sa2va", "mtime_ns": 1}})
    new = cache.fingerprint({"stage1": "abc", "model": {"path": "/models/sa2va", "mtime_ns": 2}})

    assert old != new
