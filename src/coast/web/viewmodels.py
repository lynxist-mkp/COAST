from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Literal
from urllib.parse import quote

from .i18n import (
    format_health_summary,
    get_ui_text,
    normalize_locale,
    translate_cache_summary,
    translate_event_label,
    translate_failure_kind,
    translate_issue_message,
    translate_stage_label,
)

RunStatusKey = Literal["running", "complete", "incomplete", "issue"]
PageState = Literal["default", "empty", "no_results", "selection_required"]

_TIME_RANGE_SECONDS = {
    "24h": 24 * 60 * 60,
    "72h": 72 * 60 * 60,
    "7d": 7 * 24 * 60 * 60,
}


@dataclass(frozen=True)
class NavItem:
    label: str
    href: str
    active: bool = False
    disabled: bool = False


@dataclass(frozen=True)
class RunSummaryView:
    status_key: RunStatusKey
    status_label: str
    experiment: str
    run_id: str
    stage: str
    backend: str
    scoring_mode: str
    j_score: float
    f_score: float
    jf_score: float
    completed_count: int
    selected_count: int
    run_path: str = ""
    metrics_count: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    missing_gt: int = 0
    cache_summary: str = ""
    updated_at: str = ""
    issues: list[str] = field(default_factory=list)
    failure_count: int = 0
    health_summary: str = ""
    run_dir: str = ""
    method: str = ""
    updated_at_ts: float = 0.0

    @property
    def status_class(self) -> str:
        return f"status-{self.status_key}"

    @property
    def issue_count(self) -> int:
        return len(self.issues or [])

    @property
    def completion_ratio(self) -> str:
        return f"{self.completed_count}/{self.selected_count}"


@dataclass(frozen=True)
class FailureIndexRecord:
    run_path: str
    run_id: str
    experiment: str
    run_dir: str
    updated_at: str
    updated_at_ts: float
    sample_key: str
    stage: str
    failure_kind: str
    reason: str
    error_type: str = ""
    error_message: str = ""
    source: str = ""


@dataclass(frozen=True)
class RunsFilterState:
    experiment: str = ""
    stage: str = ""
    backend: str = ""
    scoring_mode: str = ""
    status: str = ""
    time_range: str = ""
    scenario: str = ""

    @property
    def has_filters(self) -> bool:
        return any(
            [
                self.experiment,
                self.stage,
                self.backend,
                self.scoring_mode,
                self.status,
                self.time_range,
            ]
        )


@dataclass(frozen=True)
class RunsPageContext:
    page_title: str
    nav_items: list[NavItem]
    filters: RunsFilterState
    runs: list[RunSummaryView]
    selected_run: RunSummaryView | None
    page_state: PageState
    last_indexed_at: str
    export_label: str
    locale: str


@dataclass(frozen=True)
class FailureFilterState:
    run_path: str = ""
    stage: str = ""
    failure_kind: str = ""
    reason: str = ""
    error_type: str = ""

    @property
    def has_filters(self) -> bool:
        return any([self.run_path, self.stage, self.failure_kind, self.reason, self.error_type])


@dataclass(frozen=True)
class CountView:
    label: str
    value: int


@dataclass(frozen=True)
class StageBoundaryView:
    stage: str
    sample_count: int = 0
    completed: int = 0
    failed: int = 0
    missing_gt: int = 0


@dataclass(frozen=True)
class FailureRecordView:
    run_path: str
    run_id: str
    experiment: str
    run_dir: str
    updated_at: str
    sample_key: str
    stage: str
    failure_kind: str
    reason: str
    error_type: str = ""
    error_message: str = ""
    source: str = ""
    run_detail_href: str = ""
    sample_review_href: str = ""


@dataclass(frozen=True)
class RunDetailPageContext:
    page_title: str
    nav_items: list[NavItem]
    run: RunSummaryView
    event_counts: list[CountView]
    stage_start: list[StageBoundaryView]
    stage_end: list[StageBoundaryView]
    failure_counts_by_stage: list[CountView]
    failure_counts_by_kind: list[CountView]
    failure_counts_by_reason: list[CountView]
    failure_counts_by_error_type: list[CountView]
    failure_records: list[FailureRecordView]
    last_indexed_at: str
    export_label: str
    locale: str


@dataclass(frozen=True)
class FailureRunOption:
    value: str
    label: str


@dataclass(frozen=True)
class FailuresPageContext:
    page_title: str
    nav_items: list[NavItem]
    filters: FailureFilterState
    run_options: list[FailureRunOption]
    failure_counts_by_stage: list[CountView]
    failure_counts_by_kind: list[CountView]
    failure_counts_by_reason: list[CountView]
    failure_counts_by_error_type: list[CountView]
    failure_records: list[FailureRecordView]
    page_state: PageState
    last_indexed_at: str
    export_label: str
    locale: str


@dataclass(frozen=True)
class CompareFilterState:
    run_paths: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CompareRow:
    label: str
    values: list[str]
    differs: bool = False


@dataclass(frozen=True)
class ComparePageContext:
    page_title: str
    nav_items: list[NavItem]
    filters: CompareFilterState
    run_options: list[FailureRunOption]
    selected_runs: list[RunSummaryView]
    rows: list[CompareRow]
    warnings: list[str]
    page_state: PageState
    last_indexed_at: str
    export_label: str
    locale: str


@dataclass(frozen=True)
class SampleReviewFilterState:
    run_path: str = ""
    sample_key: str = ""
    frame: int = 0


@dataclass(frozen=True)
class SampleReviewPreview:
    current_frame: int
    frame_count: int
    frame_name: str
    frame_href: str = ""
    overlay_href: str = ""
    previous_frame_href: str = ""
    next_frame_href: str = ""


@dataclass(frozen=True)
class SampleReviewPageContext:
    page_title: str
    nav_items: list[NavItem]
    filters: SampleReviewFilterState
    run_options: list[FailureRunOption]
    sample_options: list[FailureRunOption]
    page_state: PageState
    last_indexed_at: str
    export_label: str
    locale: str
    run: RunSummaryView | None = None
    dataset: str = ""
    video: str = ""
    exp_id: str = ""
    sentence: str = ""
    sample_key: str = ""
    metrics_rows: list[CountView] = field(default_factory=list)
    stage1_clauses: list[str] = field(default_factory=list)
    stage1_frame_indices: list[int] = field(default_factory=list)
    stage1_selected_clip_indices: list[int] = field(default_factory=list)
    stage1_candidate_windows: list[str] = field(default_factory=list)
    preview: SampleReviewPreview | None = None
    log_entries: list[str] = field(default_factory=list)
    failure_records: list[FailureRecordView] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    previous_sample_href: str = ""
    next_sample_href: str = ""
    review_status: str = ""
    review_status_options: list[str] = field(default_factory=list)
    tags_text: str = ""
    note: str = ""
    bookmarked: bool = False
    queued_for_review: bool = False
    review_updated_at: str = ""


def _matches_time_range(run: RunSummaryView, time_range: str) -> bool:
    seconds = _TIME_RANGE_SECONDS.get(time_range)
    if seconds is None or seconds <= 0:
        return True
    if not run.updated_at_ts:
        return False
    from datetime import datetime, timezone

    now_ts = datetime.now(timezone.utc).timestamp()
    return run.updated_at_ts >= now_ts - seconds


def _filter_runs(runs: list[RunSummaryView], filters: RunsFilterState) -> list[RunSummaryView]:
    filtered = [
        run
        for run in runs
        if (not filters.experiment or filters.experiment.lower() in run.experiment.lower())
        and (not filters.stage or filters.stage.lower() == run.stage.lower())
        and (not filters.backend or filters.backend.lower() == run.backend.lower())
        and (not filters.scoring_mode or filters.scoring_mode.lower() == run.scoring_mode.lower())
        and (not filters.status or filters.status.lower() == run.status_key.lower())
        and _matches_time_range(run, filters.time_range)
    ]
    return filtered


def localize_run_summary(run: RunSummaryView, locale: str) -> RunSummaryView:
    normalized = normalize_locale(locale)
    ui = get_ui_text(normalized)
    cache_summary = translate_cache_summary(locale=normalized, hits=run.cache_hits, misses=run.cache_misses)
    return replace(
        run,
        status_label=ui["status_labels"][run.status_key],
        cache_summary=cache_summary,
        issues=[translate_issue_message(issue, normalized) for issue in run.issues],
        health_summary=format_health_summary(
            locale=normalized,
            status_key=run.status_key,
            issues_count=len(run.issues),
            selected_count=run.selected_count,
            completed_count=run.completed_count,
            metrics_count=run.metrics_count,
            failure_count=run.failure_count,
            cache_summary=cache_summary,
        ),
    )


def localize_runs(runs: list[RunSummaryView], locale: str) -> list[RunSummaryView]:
    return [localize_run_summary(run, locale) for run in runs]


def _count_views(
    counts: dict[str, int],
    *,
    locale: str,
    translate_label: Callable[[str, str], str],
) -> list[CountView]:
    items = [CountView(label=translate_label(key, locale), value=int(value)) for key, value in counts.items() if int(value) > 0]
    return sorted(items, key=lambda item: (-item.value, item.label))


def _boundary_views(entries: list[dict[str, object]], *, locale: str) -> list[StageBoundaryView]:
    views: list[StageBoundaryView] = []
    for entry in entries:
        views.append(
            StageBoundaryView(
                stage=translate_stage_label(str(entry.get("stage") or "unknown"), locale),
                sample_count=int(entry.get("sample_count") or 0),
                completed=int(entry.get("completed") or 0),
                failed=int(entry.get("failed") or 0),
                missing_gt=int(entry.get("missing_gt") or 0),
            )
        )
    return views


def _failure_record_views(records: list[dict[str, object]], *, locale: str, run_path: str = "") -> list[FailureRecordView]:
    views: list[FailureRecordView] = []
    for record in records:
        normalized_run_path = quote(run_path, safe="")
        normalized_sample_key = quote(str(record.get("sample_key") or ""), safe="")
        views.append(
            FailureRecordView(
                run_path="",
                run_id="",
                experiment="",
                run_dir="",
                updated_at="",
                sample_key=str(record.get("sample_key") or ""),
                stage=translate_stage_label(str(record.get("stage") or "unknown"), locale),
                failure_kind=translate_failure_kind(str(record.get("failure_kind") or "other"), locale),
                reason=str(record.get("reason") or ""),
                error_type=str(record.get("error_type") or ""),
                error_message=str(record.get("error_message") or ""),
                source=str(record.get("source") or ""),
                sample_review_href=(
                    f"/sample-review?run_path={normalized_run_path}&sample_key={normalized_sample_key}&lang={locale}"
                    if run_path and record.get("sample_key")
                    else ""
                ),
            )
        )
    return views


def _localized_failure_index_views(records: list[FailureIndexRecord], *, locale: str) -> list[FailureRecordView]:
    views: list[FailureRecordView] = []
    normalized_locale = normalize_locale(locale)
    for record in records:
        views.append(
            FailureRecordView(
                run_path=record.run_path,
                run_id=record.run_id,
                experiment=record.experiment,
                run_dir=record.run_dir,
                updated_at=record.updated_at,
                sample_key=record.sample_key,
                stage=translate_stage_label(record.stage, normalized_locale),
                failure_kind=translate_failure_kind(record.failure_kind, normalized_locale),
                reason=record.reason,
                error_type=record.error_type,
                error_message=record.error_message,
                source=record.source,
                run_detail_href=f"/runs/{record.run_path}?lang={normalized_locale}",
                sample_review_href=(
                    f"/sample-review?run_path={quote(record.run_path, safe='')}&sample_key={quote(record.sample_key, safe='')}"
                    f"&lang={normalized_locale}"
                ),
            )
        )
    return views


def _filter_failures(records: list[FailureIndexRecord], filters: FailureFilterState) -> list[FailureIndexRecord]:
    return [
        record
        for record in records
        if (not filters.run_path or filters.run_path == record.run_path)
        and (not filters.stage or filters.stage == record.stage)
        and (not filters.failure_kind or filters.failure_kind == record.failure_kind)
        and (not filters.reason or filters.reason == record.reason)
        and (not filters.error_type or filters.error_type == record.error_type)
    ]


def build_run_detail_page_context(
    *,
    run: RunSummaryView,
    report: dict[str, object],
    failure_report: dict[str, object],
    last_indexed_at: str,
    locale: str = "zh",
) -> RunDetailPageContext:
    normalized_locale = normalize_locale(locale)
    ui = get_ui_text(normalized_locale)
    nav_items = [
        NavItem(label=ui["nav"]["runs"], href=f"/runs?lang={normalized_locale}"),
        NavItem(label=ui["nav"]["run_detail"], href=f"/runs/{run.run_path}?lang={normalized_locale}", active=True),
        NavItem(label=ui["nav"]["compare"], href=f"/compare?lang={normalized_locale}"),
        NavItem(
            label=ui["nav"]["failures"],
            href=f"/failures?run_path={quote(run.run_path, safe='')}&lang={normalized_locale}",
        ),
        NavItem(label=ui["nav"]["sample_review"], href=f"/sample-review?run_path={quote(run.run_path, safe='')}&lang={normalized_locale}"),
    ]
    log = dict(report.get("log") or {})
    event_counts = _count_views(
        dict(log.get("event_counts") or {}),
        locale=normalized_locale,
        translate_label=translate_event_label,
    )
    counts = dict(failure_report.get("counts") or {})
    return RunDetailPageContext(
        page_title=ui["detail"]["page_title"],
        nav_items=nav_items,
        run=run,
        event_counts=event_counts,
        stage_start=_boundary_views(list(log.get("stage_start") or []), locale=normalized_locale),
        stage_end=_boundary_views(list(log.get("stage_end") or []), locale=normalized_locale),
        failure_counts_by_stage=_count_views(
            dict(counts.get("by_stage") or {}),
            locale=normalized_locale,
            translate_label=translate_stage_label,
        ),
        failure_counts_by_kind=_count_views(
            dict(counts.get("by_failure_kind") or {}),
            locale=normalized_locale,
            translate_label=translate_failure_kind,
        ),
        failure_counts_by_reason=_count_views(
            dict(counts.get("by_reason") or {}),
            locale=normalized_locale,
            translate_label=lambda key, _locale: key,
        ),
        failure_counts_by_error_type=_count_views(
            dict(counts.get("by_error_type") or {}),
            locale=normalized_locale,
            translate_label=lambda key, _locale: key,
        ),
        failure_records=_failure_record_views(
            list(failure_report.get("records") or [])[:5],
            locale=normalized_locale,
            run_path=run.run_path,
        ),
        last_indexed_at=last_indexed_at,
        export_label=ui["topbar"]["export_summary"],
        locale=normalized_locale,
    )


def build_runs_page_context(
    *,
    runs: list[RunSummaryView] | None = None,
    last_indexed_at: str = "No index available yet",
    locale: str = "zh",
    experiment: str = "",
    stage: str = "",
    backend: str = "",
    scoring_mode: str = "",
    status: str = "",
    time_range: str = "",
    scenario: str = "",
    selected_run_id: str = "",
) -> RunsPageContext:
    normalized_locale = normalize_locale(locale)
    ui = get_ui_text(normalized_locale)
    filters = RunsFilterState(
        experiment=experiment.strip(),
        stage=stage.strip(),
        backend=backend.strip(),
        scoring_mode=scoring_mode.strip(),
        status=status.strip(),
        time_range=time_range.strip(),
        scenario=scenario.strip(),
    )
    nav_items = [
        NavItem(label=ui["nav"]["runs"], href=f"/runs?lang={normalized_locale}", active=True),
        NavItem(label=ui["nav"]["run_detail"], href="#", disabled=True),
        NavItem(label=ui["nav"]["compare"], href=f"/compare?lang={normalized_locale}"),
        NavItem(label=ui["nav"]["failures"], href=f"/failures?lang={normalized_locale}"),
        NavItem(label=ui["nav"]["sample_review"], href=f"/sample-review?lang={normalized_locale}"),
    ]

    if filters.scenario == "empty":
        return RunsPageContext(
            page_title=ui["page_title"],
            nav_items=nav_items,
            filters=filters,
            runs=[],
            selected_run=None,
            page_state="empty",
            last_indexed_at=last_indexed_at,
            export_label=ui["topbar"]["export_summary"],
            locale=normalized_locale,
        )

    source_runs = list(runs or [])
    filtered_runs = _filter_runs(source_runs, filters)
    page_state: PageState = "default"
    if not source_runs:
        page_state = "empty"
    elif not filtered_runs:
        page_state = "no_results"

    selected_run = None
    if filtered_runs:
        selected_run = next((run for run in filtered_runs if run.run_id == selected_run_id), filtered_runs[0])

    return RunsPageContext(
        page_title=ui["page_title"],
        nav_items=nav_items,
        filters=filters,
        runs=filtered_runs,
        selected_run=selected_run,
        page_state=page_state,
        last_indexed_at=last_indexed_at,
        export_label=ui["topbar"]["export_summary"],
        locale=normalized_locale,
    )


def build_failures_page_context(
    *,
    runs: list[RunSummaryView] | None = None,
    failures: list[FailureIndexRecord] | None = None,
    last_indexed_at: str = "No index available yet",
    locale: str = "zh",
    run_path: str = "",
    stage: str = "",
    failure_kind: str = "",
    reason: str = "",
    error_type: str = "",
) -> FailuresPageContext:
    normalized_locale = normalize_locale(locale)
    ui = get_ui_text(normalized_locale)
    filters = FailureFilterState(
        run_path=run_path.strip(),
        stage=stage.strip(),
        failure_kind=failure_kind.strip(),
        reason=reason.strip(),
        error_type=error_type.strip(),
    )
    nav_items = [
        NavItem(label=ui["nav"]["runs"], href=f"/runs?lang={normalized_locale}"),
        NavItem(label=ui["nav"]["run_detail"], href="#", disabled=True),
        NavItem(label=ui["nav"]["compare"], href=f"/compare?lang={normalized_locale}"),
        NavItem(label=ui["nav"]["failures"], href=f"/failures?lang={normalized_locale}", active=True),
        NavItem(label=ui["nav"]["sample_review"], href=f"/sample-review?lang={normalized_locale}"),
    ]

    source_failures = sorted(
        list(failures or []),
        key=lambda item: (-item.updated_at_ts, item.sample_key, item.run_path),
    )
    filtered_failures = _filter_failures(source_failures, filters)
    page_state: PageState = "default"
    if not source_failures:
        page_state = "empty"
    elif not filtered_failures:
        page_state = "no_results"

    run_options = [
        FailureRunOption(value=run.run_path, label=f"{run.experiment} / {run.run_id}")
        for run in sorted(list(runs or []), key=lambda item: (item.experiment, item.run_id))
    ]
    counts_by_stage: dict[str, int] = {}
    counts_by_kind: dict[str, int] = {}
    counts_by_reason: dict[str, int] = {}
    counts_by_error_type: dict[str, int] = {}
    for record in filtered_failures:
        counts_by_stage[record.stage] = counts_by_stage.get(record.stage, 0) + 1
        counts_by_kind[record.failure_kind] = counts_by_kind.get(record.failure_kind, 0) + 1
        counts_by_reason[record.reason] = counts_by_reason.get(record.reason, 0) + 1
        if record.error_type:
            counts_by_error_type[record.error_type] = counts_by_error_type.get(record.error_type, 0) + 1

    return FailuresPageContext(
        page_title=ui["failures_page"]["page_title"],
        nav_items=nav_items,
        filters=filters,
        run_options=run_options,
        failure_counts_by_stage=_count_views(
            counts_by_stage,
            locale=normalized_locale,
            translate_label=translate_stage_label,
        ),
        failure_counts_by_kind=_count_views(
            counts_by_kind,
            locale=normalized_locale,
            translate_label=translate_failure_kind,
        ),
        failure_counts_by_reason=_count_views(
            counts_by_reason,
            locale=normalized_locale,
            translate_label=lambda key, _locale: key,
        ),
        failure_counts_by_error_type=_count_views(
            counts_by_error_type,
            locale=normalized_locale,
            translate_label=lambda key, _locale: key,
        ),
        failure_records=_localized_failure_index_views(filtered_failures, locale=normalized_locale),
        page_state=page_state,
        last_indexed_at=last_indexed_at,
        export_label=ui["topbar"]["export_summary"],
        locale=normalized_locale,
    )


def build_compare_page_context(
    *,
    runs: list[RunSummaryView] | None = None,
    failures: list[FailureIndexRecord] | None = None,
    last_indexed_at: str = "No index available yet",
    locale: str = "zh",
    run_paths: list[str] | None = None,
) -> ComparePageContext:
    normalized_locale = normalize_locale(locale)
    ui = get_ui_text(normalized_locale)
    source_runs = list(runs or [])
    run_options = [
        FailureRunOption(value=run.run_path, label=f"{run.experiment} / {run.run_id}")
        for run in sorted(source_runs, key=lambda item: (item.experiment, item.run_id))
    ]
    selected_paths = [path for path in (run_paths or []) if path]
    selected_runs = [run for run in source_runs if run.run_path in selected_paths]
    nav_items = [
        NavItem(label=ui["nav"]["runs"], href=f"/runs?lang={normalized_locale}"),
        NavItem(label=ui["nav"]["run_detail"], href="#", disabled=True),
        NavItem(label=ui["nav"]["compare"], href=f"/compare?lang={normalized_locale}", active=True),
        NavItem(label=ui["nav"]["failures"], href=f"/failures?lang={normalized_locale}"),
        NavItem(label=ui["nav"]["sample_review"], href=f"/sample-review?lang={normalized_locale}"),
    ]

    if not source_runs:
        return ComparePageContext(
            page_title=ui["compare_page"]["page_title"],
            nav_items=nav_items,
            filters=CompareFilterState(run_paths=selected_paths),
            run_options=run_options,
            selected_runs=[],
            rows=[],
            warnings=[],
            page_state="empty",
            last_indexed_at=last_indexed_at,
            export_label=ui["topbar"]["export_summary"],
            locale=normalized_locale,
        )

    if len(selected_runs) < 2:
        return ComparePageContext(
            page_title=ui["compare_page"]["page_title"],
            nav_items=nav_items,
            filters=CompareFilterState(run_paths=selected_paths),
            run_options=run_options,
            selected_runs=selected_runs,
            rows=[],
            warnings=[],
            page_state="selection_required",
            last_indexed_at=last_indexed_at,
            export_label=ui["topbar"]["export_summary"],
            locale=normalized_locale,
        )

    localized_runs = [localize_run_summary(run, normalized_locale) for run in selected_runs]
    failure_records = [record for record in list(failures or []) if record.run_path in selected_paths]

    def failure_count(run_path: str, *, stage: str | None = None, kind: str | None = None) -> int:
        return sum(
            1
            for record in failure_records
            if record.run_path == run_path
            and (stage is None or record.stage == stage)
            and (kind is None or record.failure_kind == kind)
        )

    rows = [
        CompareRow(label="J", values=[f"{run.j_score:.3f}" for run in localized_runs]),
        CompareRow(label="F", values=[f"{run.f_score:.3f}" for run in localized_runs]),
        CompareRow(label="J&F", values=[f"{run.jf_score:.3f}" for run in localized_runs]),
        CompareRow(label="metrics_count", values=[str(run.metrics_count) for run in localized_runs]),
        CompareRow(label="selected_count", values=[str(run.selected_count) for run in localized_runs]),
        CompareRow(label="completed_count", values=[str(run.completed_count) for run in localized_runs]),
        CompareRow(label="missing_gt", values=[str(run.missing_gt) for run in localized_runs]),
        CompareRow(label="cache_hits", values=[str(run.cache_hits) for run in localized_runs]),
        CompareRow(label="cache_misses", values=[str(run.cache_misses) for run in localized_runs]),
        CompareRow(label="stage1_failures", values=[str(failure_count(run.run_path, stage="stage1")) for run in selected_runs]),
        CompareRow(label="stage2_failures", values=[str(failure_count(run.run_path, stage="stage2")) for run in selected_runs]),
        CompareRow(
            label="sample_repair_failed",
            values=[str(failure_count(run.run_path, kind="sample_repair_failed")) for run in selected_runs],
        ),
    ]
    rows = [CompareRow(label=row.label, values=row.values, differs=len(set(row.values)) > 1) for row in rows]

    warnings: list[str] = []
    if len({run.stage for run in selected_runs}) > 1 or len({run.backend for run in selected_runs}) > 1 or len({run.scoring_mode for run in selected_runs}) > 1:
        warnings.append(ui["compare_page"]["incomparable_warning"])

    return ComparePageContext(
        page_title=ui["compare_page"]["page_title"],
        nav_items=nav_items,
        filters=CompareFilterState(run_paths=selected_paths),
        run_options=run_options,
        selected_runs=localized_runs,
        rows=rows,
        warnings=warnings,
        page_state="default",
        last_indexed_at=last_indexed_at,
        export_label=ui["topbar"]["export_summary"],
        locale=normalized_locale,
    )


def build_sample_review_page_context(
    *,
    runs: list[RunSummaryView] | None = None,
    last_indexed_at: str = "No index available yet",
    locale: str = "zh",
    run_path: str = "",
    sample_key: str = "",
    frame: int = 0,
    sample_options: list[FailureRunOption] | None = None,
    run: RunSummaryView | None = None,
    dataset: str = "",
    video: str = "",
    exp_id: str = "",
    sentence: str = "",
    metrics_rows: list[CountView] | None = None,
    stage1_clauses: list[str] | None = None,
    stage1_frame_indices: list[int] | None = None,
    stage1_selected_clip_indices: list[int] | None = None,
    stage1_candidate_windows: list[str] | None = None,
    preview: SampleReviewPreview | None = None,
    log_entries: list[str] | None = None,
    failure_records: list[FailureRecordView] | None = None,
    warnings: list[str] | None = None,
    previous_sample_href: str = "",
    next_sample_href: str = "",
    review_status: str = "",
    review_status_options: list[str] | None = None,
    tags_text: str = "",
    note: str = "",
    bookmarked: bool = False,
    queued_for_review: bool = False,
    review_updated_at: str = "",
) -> SampleReviewPageContext:
    normalized_locale = normalize_locale(locale)
    ui = get_ui_text(normalized_locale)
    run_options = [
        FailureRunOption(value=item.run_path, label=f"{item.experiment} / {item.run_id}")
        for item in sorted(list(runs or []), key=lambda value: (value.experiment, value.run_id))
    ]
    nav_items = [
        NavItem(label=ui["nav"]["runs"], href=f"/runs?lang={normalized_locale}"),
        NavItem(
            label=ui["nav"]["run_detail"],
            href=(f"/runs/{run_path}?lang={normalized_locale}" if run_path else "#"),
            disabled=not run_path,
        ),
        NavItem(label=ui["nav"]["compare"], href=f"/compare?lang={normalized_locale}"),
        NavItem(
            label=ui["nav"]["failures"],
            href=(f"/failures?run_path={quote(run_path, safe='')}&lang={normalized_locale}" if run_path else f"/failures?lang={normalized_locale}"),
        ),
        NavItem(
            label=ui["nav"]["sample_review"],
            href=(
                f"/sample-review?run_path={quote(run_path, safe='')}&sample_key={quote(sample_key, safe='')}&lang={normalized_locale}"
                if run_path and sample_key
                else f"/sample-review?run_path={quote(run_path, safe='')}&lang={normalized_locale}" if run_path else f"/sample-review?lang={normalized_locale}"
            ),
            active=True,
        ),
    ]
    page_state: PageState = "default"
    if not run_path or not sample_key:
        page_state = "selection_required"
    return SampleReviewPageContext(
        page_title=ui["sample_review_page"]["page_title"],
        nav_items=nav_items,
        filters=SampleReviewFilterState(run_path=run_path, sample_key=sample_key, frame=frame),
        run_options=run_options,
        sample_options=list(sample_options or []),
        page_state=page_state,
        last_indexed_at=last_indexed_at,
        export_label=ui["topbar"]["export_summary"],
        locale=normalized_locale,
        run=run,
        dataset=dataset,
        video=video,
        exp_id=exp_id,
        sentence=sentence,
        sample_key=sample_key,
        metrics_rows=list(metrics_rows or []),
        stage1_clauses=list(stage1_clauses or []),
        stage1_frame_indices=list(stage1_frame_indices or []),
        stage1_selected_clip_indices=list(stage1_selected_clip_indices or []),
        stage1_candidate_windows=list(stage1_candidate_windows or []),
        preview=preview,
        log_entries=list(log_entries or []),
        failure_records=list(failure_records or []),
        warnings=list(warnings or []),
        previous_sample_href=previous_sample_href,
        next_sample_href=next_sample_href,
        review_status=review_status,
        review_status_options=list(review_status_options or []),
        tags_text=tags_text,
        note=note,
        bookmarked=bookmarked,
        queued_for_review=queued_for_review,
        review_updated_at=review_updated_at,
    )
