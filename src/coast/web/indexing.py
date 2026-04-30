from __future__ import annotations

import asyncio
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Iterable

from coast.reports.failures import collect_failure_records
from coast.reports.run_validation import load_run_bundle, summarize_state_metrics, validate_run_bundle

from .sample_review import load_samples_csv
from .i18n import DEFAULT_LOCALE, format_snapshot_label
from .viewmodels import FailureIndexRecord, RunStatusKey, RunSummaryView, SampleIndexRecord

_STATUS_LABELS: dict[RunStatusKey, str] = {
    "running": "运行中",
    "complete": "已完成",
    "incomplete": "不完整",
    "issue": "异常/有问题",
}

_FAILURE_EVENTS = {"sample_failed", "sample_repair_failed", "sample_skipped"}
_ARTIFACT_FILES = (
    "summary.json",
    "state.json",
    "metrics.jsonl",
    "selected_keys.txt",
    "samples.csv",
    "logs/run.log",
)
DEFAULT_OUTPUT_ROOT = Path("/mnt/csip-500/share/fuyijun/coast-runs")


def _default_cache_root() -> Path:
    base = os.environ.get("XDG_CACHE_HOME")
    if base:
        return Path(base).expanduser() / "coast" / "web"
    return Path.home() / ".cache" / "coast" / "web"


def _format_timestamp(value: float) -> str:
    if value <= 0:
        return ""
    return datetime.fromtimestamp(value, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _to_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return default


def _to_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return int(value)
    return default


def _run_updated_at_ts(run_dir: Path) -> float:
    timestamps: list[float] = []
    for rel_path in _ARTIFACT_FILES:
        path = run_dir / rel_path
        if path.exists():
            timestamps.append(path.stat().st_mtime)
    if run_dir.exists():
        timestamps.append(run_dir.stat().st_mtime)
    return max(timestamps, default=0.0)


def _extract_run_status(report: dict[str, Any]) -> RunStatusKey:
    log = report.get("log") or {}
    event_counts = log.get("event_counts") or {}

    if report.get("ok"):
        return "complete"

    if report.get("status") == "incomplete":
        has_progress = any(
            _to_int(event_counts.get(name)) > 0
            for name in ("sample_completed", "sample_failed", "sample_repair_failed")
        )
        if has_progress:
            return "running"
        return "incomplete"
    return "issue"


def _summarize_failure_count(bundle) -> int:
    state = bundle.state
    if state is None:
        return 0
    covered_keys: set[str] = set(state.skips)
    record_count = len(state.skips)
    seen_log_keys: set[str] = set()
    for entry in bundle.log_entries:
        if str(entry.get("event") or "") not in _FAILURE_EVENTS:
            continue
        key = str(entry.get("key") or "")
        if not key or key in covered_keys or key in seen_log_keys:
            continue
        seen_log_keys.add(key)
        record_count += 1
    return record_count


def _build_cache_summary(summary: dict[str, Any], log: dict[str, Any]) -> str:
    cache_hits = summary.get("cache_hits")
    cache_misses = summary.get("cache_misses")
    if cache_hits is None:
        cache_hits = _to_int((log.get("cache_counts") or {}).get("cache_hit"))
    if cache_misses is None:
        cache_misses = _to_int((log.get("cache_counts") or {}).get("cache_miss"))
    return f"{_to_int(cache_hits)} hit / {_to_int(cache_misses)} miss"


def _build_health_summary(
    *,
    status: RunStatusKey,
    issues: list[str],
    selected_count: int,
    completed_count: int,
    metrics_count: int,
    failure_count: int,
    cache_summary: str,
) -> str:
    if status == "complete":
        if issues:
            return f"Validation completed with {len(issues)} issue(s) and {failure_count} failure event(s)."
        return f"Validation completed cleanly with {metrics_count} metrics and {cache_summary}."
    if status == "running":
        return f"Run is still executing: {completed_count}/{selected_count} samples finished and {failure_count} failure event(s) observed."
    if status == "incomplete":
        return "Artifacts are partially readable, but the run has not reached a trustworthy complete state."
    return f"Validation surfaced {len(issues)} issue(s) across {failure_count} failure event(s)."


def _summary_value(summary: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in summary and summary[key] is not None:
            return summary[key]
    return default


def _build_view(run_dir: Path, *, output_root: Path) -> RunSummaryView:
    bundle = load_run_bundle(run_dir)
    report = validate_run_bundle(bundle)
    summary = report.get("summary") or {}
    log = report.get("log") or {}
    state = bundle.state
    metrics_summary = report.get("metrics", {}).get("summary") or {}

    stage = str(_summary_value(summary, "stage", default="unknown") or "unknown")
    selected_count = _to_int(_summary_value(summary, "execution_count", "count"), len(state.selected) if state else 0)
    if selected_count <= 0 and state is not None:
        selected_count = len(state.selected)

    if stage == "stage1":
        completed_count = _to_int(_summary_value(summary, "stage1_completed"), len(state.completed) if state else 0)
    else:
        completed_count = _to_int(_summary_value(summary, "stage2_completed"), len(state.completed) if state else 0)
    if completed_count <= 0 and state is not None:
        completed_count = len(state.completed)

    metrics_count = _to_int(_summary_value(summary, "metrics_count"), _to_int(metrics_summary.get("count")))
    if metrics_count <= 0 and state is not None:
        metrics_count = len(state.metrics)

    cache_hits = _to_int(_summary_value(summary, "cache_hits"), _to_int((log.get("cache_counts") or {}).get("cache_hit")))
    cache_misses = _to_int(_summary_value(summary, "cache_misses"), _to_int((log.get("cache_counts") or {}).get("cache_miss")))
    missing_gt = _to_int(_summary_value(summary, "missing_gt"), len(state.skips) if state else 0)
    if missing_gt < 0:
        missing_gt = 0

    status = _extract_run_status(report)
    issues = list(report.get("issues") or [])
    failure_count = _summarize_failure_count(bundle)
    cache_summary = _build_cache_summary(summary, log)
    updated_at_ts = _run_updated_at_ts(run_dir)

    metric_values = {
        "J": _to_float(_summary_value(summary, "J"), _to_float(metrics_summary.get("J"))),
        "F": _to_float(_summary_value(summary, "F"), _to_float(metrics_summary.get("F"))),
        "J&F": _to_float(_summary_value(summary, "J&F"), _to_float(metrics_summary.get("J&F"))),
    }

    try:
        experiment = run_dir.parent.relative_to(output_root).as_posix()
    except ValueError:
        experiment = run_dir.parent.name
    try:
        run_path = run_dir.relative_to(output_root).as_posix()
    except ValueError:
        run_path = f"{experiment}/{run_dir.name}" if experiment else run_dir.name

    return RunSummaryView(
        status_key=status,
        status_label=_STATUS_LABELS[status],
        experiment=experiment,
        run_id=run_dir.name,
        run_path=run_path,
        stage=stage,
        backend=str(_summary_value(summary, "stage2_backend", "backend", default="") or ""),
        scoring_mode=str(_summary_value(summary, "scoring_mode", default="") or ""),
        j_score=metric_values["J"],
        f_score=metric_values["F"],
        jf_score=metric_values["J&F"],
        completed_count=completed_count,
        selected_count=selected_count,
        metrics_count=metrics_count,
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        missing_gt=missing_gt,
        cache_summary=cache_summary,
        updated_at=_format_timestamp(updated_at_ts),
        issues=issues,
        failure_count=failure_count,
        health_summary=_build_health_summary(
            status=status,
            issues=issues,
            selected_count=selected_count,
            completed_count=completed_count,
            metrics_count=metrics_count,
            failure_count=failure_count,
            cache_summary=cache_summary,
        ),
        run_dir=str(run_dir),
        method=str(_summary_value(summary, "method", default="") or ""),
        updated_at_ts=updated_at_ts,
    )


@dataclass(frozen=True)
class RunIndexSnapshot:
    output_root: str | None
    generated_at: str
    generated_at_ts: float
    runs: list[RunSummaryView]
    failures: list[FailureIndexRecord]
    samples: list[SampleIndexRecord]

    def display_label(self, locale: str = DEFAULT_LOCALE) -> str:
        return format_snapshot_label(locale=locale, count=len(self.runs), generated_at=self.generated_at)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 3,
            "output_root": self.output_root,
            "generated_at": self.generated_at,
            "generated_at_ts": self.generated_at_ts,
            "runs": [
                {
                    "status_key": run.status_key,
                    "status_label": run.status_label,
                    "experiment": run.experiment,
                    "run_id": run.run_id,
                    "run_path": run.run_path,
                    "stage": run.stage,
                    "backend": run.backend,
                    "scoring_mode": run.scoring_mode,
                    "j_score": run.j_score,
                    "f_score": run.f_score,
                    "jf_score": run.jf_score,
                    "completed_count": run.completed_count,
                    "selected_count": run.selected_count,
                    "metrics_count": run.metrics_count,
                    "cache_hits": run.cache_hits,
                    "cache_misses": run.cache_misses,
                    "missing_gt": run.missing_gt,
                    "cache_summary": run.cache_summary,
                    "updated_at": run.updated_at,
                    "issues": run.issues or [],
                    "failure_count": run.failure_count,
                    "health_summary": run.health_summary,
                    "run_dir": run.run_dir,
                    "method": run.method,
                    "updated_at_ts": run.updated_at_ts,
                }
                for run in self.runs
            ],
            "failures": [
                {
                    "run_path": record.run_path,
                    "run_id": record.run_id,
                    "experiment": record.experiment,
                    "run_dir": record.run_dir,
                    "updated_at": record.updated_at,
                    "updated_at_ts": record.updated_at_ts,
                    "sample_key": record.sample_key,
                    "stage": record.stage,
                    "failure_kind": record.failure_kind,
                    "reason": record.reason,
                    "error_type": record.error_type,
                    "error_message": record.error_message,
                    "source": record.source,
                }
                for record in self.failures
            ],
            "samples": [
                {
                    "run_path": sample.run_path,
                    "run_id": sample.run_id,
                    "experiment": sample.experiment,
                    "run_dir": sample.run_dir,
                    "sample_key": sample.sample_key,
                    "dataset": sample.dataset,
                    "video": sample.video,
                    "exp_id": sample.exp_id,
                    "sentence": sample.sentence,
                    "sample_order": sample.sample_order,
                    "run_updated_at_ts": sample.run_updated_at_ts,
                    "has_metrics": sample.has_metrics,
                    "has_failure": sample.has_failure,
                }
                for sample in self.samples
            ],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RunIndexSnapshot":
        if payload.get("version") != 3:
            raise ValueError("Unsupported snapshot version")
        runs = [
            RunSummaryView(
                status_key=item["status_key"],
                status_label=item["status_label"],
                experiment=item["experiment"],
                run_id=item["run_id"],
                run_path=str(item.get("run_path") or f"{item['experiment']}/{item['run_id']}"),
                stage=item["stage"],
                backend=item["backend"],
                scoring_mode=item["scoring_mode"],
                j_score=float(item["j_score"]),
                f_score=float(item["f_score"]),
                jf_score=float(item["jf_score"]),
                completed_count=int(item["completed_count"]),
                selected_count=int(item["selected_count"]),
                metrics_count=int(item.get("metrics_count", 0)),
                cache_hits=int(item.get("cache_hits", 0)),
                cache_misses=int(item.get("cache_misses", 0)),
                missing_gt=int(item.get("missing_gt", 0)),
                cache_summary=str(item.get("cache_summary") or ""),
                updated_at=str(item.get("updated_at") or ""),
                issues=list(item.get("issues") or []),
                failure_count=int(item.get("failure_count", 0)),
                health_summary=str(item.get("health_summary") or ""),
                run_dir=str(item.get("run_dir") or ""),
                method=str(item.get("method") or ""),
                updated_at_ts=float(item.get("updated_at_ts") or 0.0),
            )
            for item in payload.get("runs") or []
        ]
        failure_items = payload.get("failures")
        if not isinstance(failure_items, list):
            raise ValueError("Snapshot is missing failure index")
        failures = [
            FailureIndexRecord(
                run_path=str(item.get("run_path") or ""),
                run_id=str(item.get("run_id") or ""),
                experiment=str(item.get("experiment") or ""),
                run_dir=str(item.get("run_dir") or ""),
                updated_at=str(item.get("updated_at") or ""),
                updated_at_ts=float(item.get("updated_at_ts") or 0.0),
                sample_key=str(item.get("sample_key") or ""),
                stage=str(item.get("stage") or "unknown"),
                failure_kind=str(item.get("failure_kind") or "other"),
                reason=str(item.get("reason") or ""),
                error_type=str(item.get("error_type") or ""),
                error_message=str(item.get("error_message") or ""),
                source=str(item.get("source") or ""),
            )
            for item in failure_items
        ]
        sample_items = payload.get("samples")
        if not isinstance(sample_items, list):
            raise ValueError("Snapshot is missing sample index")
        samples = [
            SampleIndexRecord(
                run_path=str(item.get("run_path") or ""),
                run_id=str(item.get("run_id") or ""),
                experiment=str(item.get("experiment") or ""),
                run_dir=str(item.get("run_dir") or ""),
                sample_key=str(item.get("sample_key") or ""),
                dataset=str(item.get("dataset") or ""),
                video=str(item.get("video") or ""),
                exp_id=str(item.get("exp_id") or ""),
                sentence=str(item.get("sentence") or ""),
                sample_order=int(item.get("sample_order") or 0),
                run_updated_at_ts=float(item.get("run_updated_at_ts") or 0.0),
                has_metrics=bool(item.get("has_metrics")),
                has_failure=bool(item.get("has_failure")),
            )
            for item in sample_items
        ]
        return cls(
            output_root=payload.get("output_root"),
            generated_at=str(payload.get("generated_at") or ""),
            generated_at_ts=float(payload.get("generated_at_ts") or 0.0),
            runs=runs,
            failures=failures,
            samples=samples,
        )


class WebRunIndexService:
    def __init__(
        self,
        *,
        output_root: Path | str | None = None,
        cache_root: Path | str | None = None,
        refresh_interval_seconds: float = 60.0,
    ) -> None:
        self.output_root = Path(output_root).expanduser() if output_root else None
        self.cache_root = Path(cache_root).expanduser() if cache_root else _default_cache_root()
        self.refresh_interval_seconds = refresh_interval_seconds
        self._snapshot: RunIndexSnapshot | None = None
        self._lock = RLock()

    @classmethod
    def from_environment(
        cls,
        *,
        output_root: Path | str | None = None,
        cache_root: Path | str | None = None,
        refresh_interval_seconds: float = 60.0,
    ) -> "WebRunIndexService":
        if output_root is None:
            env_output_root = os.environ.get("COAST_OUTPUT_ROOT")
            output_root = Path(env_output_root).expanduser() if env_output_root else DEFAULT_OUTPUT_ROOT
        return cls(
            output_root=output_root,
            cache_root=cache_root,
            refresh_interval_seconds=refresh_interval_seconds,
        )

    @property
    def cache_path(self) -> Path:
        if self.output_root is None:
            return self.cache_root / "runs-index-empty.json"
        digest = hashlib.sha1(str(self.output_root).encode("utf-8")).hexdigest()[:16]
        return self.cache_root / f"runs-index-{digest}.json"

    def _empty_snapshot(self) -> RunIndexSnapshot:
        now = datetime.now(timezone.utc)
        return RunIndexSnapshot(
            output_root=str(self.output_root) if self.output_root else None,
            generated_at=now.strftime("%Y-%m-%d %H:%M UTC"),
            generated_at_ts=now.timestamp(),
            runs=[],
            failures=[],
            samples=[],
        )

    def _discover_run_dirs(self) -> Iterable[Path]:
        if self.output_root is None or not self.output_root.exists():
            return []
        run_dirs: list[Path] = []
        for path in self.output_root.rglob("*"):
            if not path.is_dir():
                continue
            if any((path / rel_path).exists() for rel_path in _ARTIFACT_FILES):
                run_dirs.append(path)
        run_dirs.sort(key=lambda item: item.relative_to(self.output_root).as_posix())
        return run_dirs

    def _build_snapshot(self) -> RunIndexSnapshot:
        if self.output_root is None:
            return self._empty_snapshot()
        runs: list[RunSummaryView] = []
        failures: list[FailureIndexRecord] = []
        samples: list[SampleIndexRecord] = []
        for run_dir in self._discover_run_dirs():
            run = _build_view(run_dir, output_root=self.output_root)
            runs.append(run)
            failure_report = collect_failure_records(run_dir)
            sample_keys_with_failures = {
                str(record.get("sample_key") or "")
                for record in failure_report.get("records") or []
                if str(record.get("sample_key") or "")
            }
            for record in failure_report.get("records") or []:
                failures.append(
                    FailureIndexRecord(
                        run_path=run.run_path,
                        run_id=run.run_id,
                        experiment=run.experiment,
                        run_dir=run.run_dir,
                        updated_at=run.updated_at,
                        updated_at_ts=run.updated_at_ts,
                        sample_key=str(record.get("sample_key") or ""),
                        stage=str(record.get("stage") or "unknown"),
                        failure_kind=str(record.get("failure_kind") or "other"),
                        reason=str(record.get("reason") or ""),
                        error_type=str(record.get("error_type") or ""),
                        error_message=str(record.get("error_message") or ""),
                        source=str(record.get("source") or ""),
                    )
                )
            bundle = load_run_bundle(run_dir)
            metric_keys = {
                str(item.get("sample_key") or "")
                for item in bundle.metrics_lines
                if str(item.get("sample_key") or "")
            }
            for sample_order, sample in enumerate(load_samples_csv(run_dir)):
                samples.append(
                    SampleIndexRecord(
                        run_path=run.run_path,
                        run_id=run.run_id,
                        experiment=run.experiment,
                        run_dir=run.run_dir,
                        sample_key=sample.sample_key,
                        dataset=sample.dataset,
                        video=sample.video,
                        exp_id=sample.exp_id,
                        sentence=sample.sentence,
                        sample_order=sample_order,
                        run_updated_at_ts=run.updated_at_ts,
                        has_metrics=sample.sample_key in metric_keys,
                        has_failure=sample.sample_key in sample_keys_with_failures,
                    )
                )
        failures.sort(key=lambda item: (-item.updated_at_ts, item.sample_key, item.run_path))
        samples.sort(key=lambda item: (-item.run_updated_at_ts, item.run_path, item.sample_order))
        now = datetime.now(timezone.utc)
        return RunIndexSnapshot(
            output_root=str(self.output_root),
            generated_at=now.strftime("%Y-%m-%d %H:%M UTC"),
            generated_at_ts=now.timestamp(),
            runs=runs,
            failures=failures,
            samples=samples,
        )

    def _write_snapshot(self, snapshot: RunIndexSnapshot) -> None:
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(snapshot.to_dict(), indent=2, ensure_ascii=False))

    def load_cached_snapshot(self) -> RunIndexSnapshot | None:
        if self.output_root is None:
            snapshot = self._empty_snapshot()
            with self._lock:
                self._snapshot = snapshot
            return snapshot
        try:
            payload = json.loads(self.cache_path.read_text())
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return None
        try:
            snapshot = RunIndexSnapshot.from_dict(payload)
        except (TypeError, ValueError):
            return None
        if snapshot.output_root != str(self.output_root):
            return None
        with self._lock:
            self._snapshot = snapshot
        return snapshot

    def current_snapshot(self) -> RunIndexSnapshot:
        with self._lock:
            snapshot = self._snapshot
        if snapshot is not None:
            return snapshot
        cached = self.load_cached_snapshot()
        if cached is not None:
            return cached
        return self.refresh()

    def initialize(self) -> RunIndexSnapshot:
        cached = self.load_cached_snapshot()
        if cached is not None:
            return cached
        return self.refresh()

    def refresh(self) -> RunIndexSnapshot:
        snapshot = self._build_snapshot()
        with self._lock:
            self._snapshot = snapshot
        self._write_snapshot(snapshot)
        return snapshot

    async def refresh_forever(self) -> None:
        if self.output_root is None or self.refresh_interval_seconds <= 0:
            return
        try:
            while True:
                await asyncio.sleep(self.refresh_interval_seconds)
                await asyncio.to_thread(self.refresh)
        except asyncio.CancelledError:
            raise


__all__ = [
    "DEFAULT_OUTPUT_ROOT",
    "RunIndexSnapshot",
    "WebRunIndexService",
]
