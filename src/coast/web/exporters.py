from __future__ import annotations

import csv
import io
from collections import Counter

from .viewmodels import CompareRow, FailureIndexRecord, ReviewSampleView, RunSummaryView


def encode_csv_bytes(headers: list[str], rows: list[dict[str, str]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=headers, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buffer.getvalue().encode("utf-8-sig")


def build_run_summary_csv(run: RunSummaryView, failures: list[FailureIndexRecord]) -> bytes:
    run_failures = [record for record in failures if record.run_path == run.run_path]
    by_stage = Counter(record.stage for record in run_failures)
    by_kind = Counter(record.failure_kind for record in run_failures)
    headers = [
        "experiment",
        "run_id",
        "run_path",
        "run_dir",
        "stage",
        "backend",
        "scoring_mode",
        "method",
        "status",
        "J",
        "F",
        "J&F",
        "metrics_count",
        "selected_count",
        "completed_count",
        "skips_count",
        "missing_gt",
        "cache_hits",
        "cache_misses",
        "updated_at",
        "stage1_failures",
        "stage2_failures",
        "sample_failed",
        "sample_repair_failed",
    ]
    rows = [
        {
            "experiment": run.experiment,
            "run_id": run.run_id,
            "run_path": run.run_path,
            "run_dir": run.run_dir,
            "stage": run.stage,
            "backend": run.backend,
            "scoring_mode": run.scoring_mode,
            "method": run.method,
            "status": run.status_key,
            "J": f"{run.j_score:.3f}",
            "F": f"{run.f_score:.3f}",
            "J&F": f"{run.jf_score:.3f}",
            "metrics_count": str(run.metrics_count),
            "selected_count": str(run.selected_count),
            "completed_count": str(run.completed_count),
            "skips_count": str(max(run.selected_count - run.completed_count, 0)),
            "missing_gt": str(run.missing_gt),
            "cache_hits": str(run.cache_hits),
            "cache_misses": str(run.cache_misses),
            "updated_at": run.updated_at,
            "stage1_failures": str(by_stage.get("stage1", 0)),
            "stage2_failures": str(by_stage.get("stage2", 0)),
            "sample_failed": str(by_kind.get("sample_failed", 0)),
            "sample_repair_failed": str(by_kind.get("sample_repair_failed", 0)),
        }
    ]
    return encode_csv_bytes(headers, rows)


def build_compare_csv(selected_runs: list[RunSummaryView], rows: list[CompareRow]) -> bytes:
    run_columns = [f"{run.experiment}/{run.run_id}" for run in selected_runs]
    headers = ["field", "differs", *run_columns]
    payload_rows: list[dict[str, str]] = []
    for row in rows:
        item = {"field": row.label, "differs": "true" if row.differs else "false"}
        item.update({column: value for column, value in zip(run_columns, row.values, strict=False)})
        payload_rows.append(item)
    return encode_csv_bytes(headers, payload_rows)


def build_reviews_csv(records: list[ReviewSampleView]) -> bytes:
    headers = [
        "run_path",
        "experiment",
        "run_id",
        "sample_key",
        "dataset",
        "video",
        "exp_id",
        "sentence",
        "review_status",
        "tags",
        "bookmarked",
        "queued_for_review",
        "updated_at",
        "has_failure",
        "has_metrics",
    ]
    rows = [
        {
            "run_path": record.run_path,
            "experiment": record.experiment,
            "run_id": record.run_id,
            "sample_key": record.sample_key,
            "dataset": record.dataset,
            "video": record.video,
            "exp_id": record.exp_id,
            "sentence": record.sentence,
            "review_status": record.review_status,
            "tags": "; ".join(record.tags),
            "bookmarked": "true" if record.bookmarked else "false",
            "queued_for_review": "true" if record.queued_for_review else "false",
            "updated_at": record.updated_at,
            "has_failure": "true" if record.has_failure else "false",
            "has_metrics": "true" if record.has_metrics else "false",
        }
        for record in records
    ]
    return encode_csv_bytes(headers, rows)


def build_failures_csv(records: list[FailureIndexRecord]) -> bytes:
    headers = [
        "run_path",
        "experiment",
        "run_id",
        "run_dir",
        "updated_at",
        "sample_key",
        "stage",
        "failure_kind",
        "reason",
        "error_type",
        "error_message",
        "source",
    ]
    rows = [
        {
            "run_path": record.run_path,
            "experiment": record.experiment,
            "run_id": record.run_id,
            "run_dir": record.run_dir,
            "updated_at": record.updated_at,
            "sample_key": record.sample_key,
            "stage": record.stage,
            "failure_kind": record.failure_kind,
            "reason": record.reason,
            "error_type": record.error_type,
            "error_message": record.error_message,
            "source": record.source,
        }
        for record in records
    ]
    return encode_csv_bytes(headers, rows)


__all__ = [
    "build_compare_csv",
    "build_failures_csv",
    "build_reviews_csv",
    "build_run_summary_csv",
    "encode_csv_bytes",
]
