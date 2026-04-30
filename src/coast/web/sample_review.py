from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from coast.reports.failures import collect_failure_records
from coast.reports.run_validation import load_run_bundle

from .review_store import ReviewRecord

_FRAME_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class SampleRow:
    sample_key: str
    dataset: str
    video: str
    exp_id: str
    frame_dir: Path
    sentence: str


@dataclass(frozen=True)
class Stage1Summary:
    clauses: list[str]
    frame_indices: list[int]
    selected_clip_indices: list[int]
    candidate_windows: list[list[int]]


@dataclass(frozen=True)
class SampleReviewData:
    sample: SampleRow
    metrics: dict[str, float]
    mask_path: str
    stage1_summary: Stage1Summary | None
    failure_records: list[dict[str, Any]]
    log_entries: list[dict[str, Any]]
    frame_paths: list[Path]
    current_frame: int
    warnings: list[str]
    previous_sample_key: str | None
    next_sample_key: str | None
    review_record: ReviewRecord


def load_samples_csv(run_dir: Path) -> list[SampleRow]:
    path = run_dir / "samples.csv"
    if not path.exists():
        return []
    rows: list[SampleRow] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw_sentence = str(row.get("sentence") or "")
            try:
                sentence = json.loads(raw_sentence)
            except json.JSONDecodeError:
                sentence = raw_sentence
            rows.append(
                SampleRow(
                    sample_key=str(row.get("key") or ""),
                    dataset=str(row.get("dataset") or ""),
                    video=str(row.get("video") or ""),
                    exp_id=str(row.get("exp_id") or ""),
                    frame_dir=Path(str(row.get("frame_dir") or "")).expanduser(),
                    sentence=str(sentence or ""),
                )
            )
    return rows


def sample_options(run_dir: Path) -> list[SampleRow]:
    return load_samples_csv(run_dir)


def _metrics_by_key(run_dir: Path) -> dict[str, dict[str, Any]]:
    bundle = load_run_bundle(run_dir)
    return {
        str(item.get("sample_key") or ""): dict(item)
        for item in bundle.metrics_lines
        if str(item.get("sample_key") or "")
    }


def _stage1_artifact_path(run_dir: Path, sample_key: str) -> Path:
    return run_dir / "artifacts" / "stage1" / f"{sample_key.replace('/', '__')}.json"


def _load_stage1_summary(run_dir: Path, sample_key: str) -> Stage1Summary | None:
    path = _stage1_artifact_path(run_dir, sample_key)
    try:
        payload = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    return Stage1Summary(
        clauses=[str(item) for item in payload.get("clauses") or []],
        frame_indices=[int(item) for item in payload.get("frame_indices") or []],
        selected_clip_indices=[int(item) for item in payload.get("selected_clip_indices") or []],
        candidate_windows=[
            [int(value) for value in window]
            for window in payload.get("candidate_windows") or []
            if isinstance(window, list)
        ],
    )


def _frame_paths(frame_dir: Path) -> list[Path]:
    if not frame_dir.exists():
        return []
    paths = [path for path in frame_dir.iterdir() if path.is_file() and path.suffix.lower() in _FRAME_SUFFIXES]
    return sorted(paths)


def _current_frame(frame: int, frame_count: int) -> int:
    if frame_count <= 0:
        return 0
    if frame < 0:
        return 0
    if frame >= frame_count:
        return frame_count - 1
    return frame


def load_sample_review_data(
    *,
    run_dir: Path,
    sample_key: str,
    frame: int,
    review_record: ReviewRecord,
) -> SampleReviewData:
    samples = load_samples_csv(run_dir)
    sample_index = next((index for index, item in enumerate(samples) if item.sample_key == sample_key), None)
    if sample_index is None:
        raise KeyError(sample_key)
    sample = samples[sample_index]
    metrics_map = _metrics_by_key(run_dir)
    metric = metrics_map.get(sample_key) or {}
    frame_paths = _frame_paths(sample.frame_dir)
    warnings: list[str] = []
    if not frame_paths:
        warnings.append("frame_dir_missing")
    stage1_summary = _load_stage1_summary(run_dir, sample_key)
    if stage1_summary is None:
        warnings.append("stage1_missing")
    mask_path = str(metric.get("mask_path") or "")
    if not mask_path:
        warnings.append("mask_missing")
    failure_report = collect_failure_records(run_dir)
    failure_records = [record for record in failure_report.get("records") or [] if str(record.get("sample_key") or "") == sample_key]
    log_entries = [
        entry
        for entry in load_run_bundle(run_dir).log_entries
        if str(entry.get("key") or "") == sample_key
    ]
    previous_sample_key = samples[sample_index - 1].sample_key if sample_index > 0 else None
    next_sample_key = samples[sample_index + 1].sample_key if sample_index + 1 < len(samples) else None
    return SampleReviewData(
        sample=sample,
        metrics={
            "J": float(metric.get("J", 0.0) or 0.0),
            "F": float(metric.get("F", 0.0) or 0.0),
            "J&F": float(metric.get("J&F", 0.0) or 0.0),
        },
        mask_path=mask_path,
        stage1_summary=stage1_summary,
        failure_records=failure_records,
        log_entries=log_entries,
        frame_paths=frame_paths,
        current_frame=_current_frame(frame, len(frame_paths)),
        warnings=warnings,
        previous_sample_key=previous_sample_key,
        next_sample_key=next_sample_key,
        review_record=review_record,
    )


def resolve_frame_path(*, run_dir: Path, sample_key: str, frame: int) -> Path:
    sample = next((item for item in load_samples_csv(run_dir) if item.sample_key == sample_key), None)
    if sample is None:
        raise KeyError(sample_key)
    frame_paths = _frame_paths(sample.frame_dir)
    if frame < 0 or frame >= len(frame_paths):
        raise IndexError(frame)
    return frame_paths[frame]


def render_mask_overlay(*, run_dir: Path, sample_key: str, frame: int) -> bytes:
    sample = next((item for item in load_samples_csv(run_dir) if item.sample_key == sample_key), None)
    if sample is None:
        raise KeyError(sample_key)
    metric = _metrics_by_key(run_dir).get(sample_key)
    if metric is None or not metric.get("mask_path"):
        raise FileNotFoundError("mask_path")
    frame_path = resolve_frame_path(run_dir=run_dir, sample_key=sample_key, frame=frame)
    mask_path = run_dir / str(metric.get("mask_path"))
    masks = np.load(mask_path)
    if frame < 0 or frame >= len(masks):
        raise IndexError(frame)

    base = Image.open(frame_path).convert("RGBA")
    mask = np.asarray(masks[frame]).astype(np.uint8)
    mask_image = Image.fromarray(mask * 180, mode="L")
    if mask_image.size != base.size:
        mask_image = mask_image.resize(base.size, Image.Resampling.NEAREST)
    tint = Image.new("RGBA", base.size, (226, 74, 59, 0))
    tint.putalpha(mask_image)
    composed = Image.alpha_composite(base, tint)
    buffer = io.BytesIO()
    composed.save(buffer, format="PNG")
    return buffer.getvalue()


__all__ = [
    "SampleReviewData",
    "SampleRow",
    "Stage1Summary",
    "load_sample_review_data",
    "load_samples_csv",
    "render_mask_overlay",
    "resolve_frame_path",
    "sample_options",
]
