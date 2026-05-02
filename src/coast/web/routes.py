from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, Request
from fastapi import Form
from fastapi import Query
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from fastapi import HTTPException

from coast.reports.failures import collect_failure_records
from coast.reports.run_validation import load_run_bundle, validate_run_bundle

from .exporters import build_compare_csv, build_failures_csv, build_reviews_csv, build_run_summary_csv
from .i18n import get_ui_text, normalize_locale
from .review_store import REVIEW_STATUS_OPTIONS
from .sample_review import load_sample_review_data, render_mask_overlay, resolve_frame_path, sample_options
from .viewmodels import (
    CountView,
    FailureRecordView,
    FailureRunOption,
    SampleReviewPreview,
    ReviewsFilterState,
    _reviews_query_string,
    build_compare_rows,
    build_compare_page_context,
    build_failures_page_context,
    build_review_sample_views,
    build_reviews_page_context,
    filter_failure_index_records,
    filter_review_sample_views,
    build_run_detail_page_context,
    build_runs_page_context,
    build_sample_review_page_context,
    localize_run_summary,
    localize_runs,
)

router = APIRouter()


def _query_value(request: Request, name: str, default: str = "") -> str:
    return str(request.query_params.get(name, default) or default)


def _current_locale(request: Request, explicit: str = "") -> str:
    return normalize_locale(explicit or _query_value(request, "lang"))


def _resolve_snapshot_run(request: Request, run_path: str, ui: dict[str, object]):
    service = getattr(request.app.state, "web_index_service", None)
    snapshot = service.current_snapshot() if service is not None else None
    if snapshot is None:
        raise HTTPException(status_code=404, detail=ui["detail"]["not_found"])
    run = next((item for item in snapshot.runs if item.run_path == run_path), None)
    if run is None:
        raise HTTPException(status_code=404, detail=ui["detail"]["not_found"])
    return snapshot, run


def _require_csv_format(export_format: str) -> None:
    if (export_format or "csv").strip().lower() != "csv":
        raise HTTPException(status_code=400, detail="Only csv export is supported.")


def _csv_download_response(*, content: bytes, filename: str) -> Response:
    return Response(
        content=content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/", response_class=HTMLResponse)
async def runs_home(request: Request) -> HTMLResponse:
    return await runs_index(
        request,
        experiment=_query_value(request, "experiment"),
        stage=_query_value(request, "stage"),
        backend=_query_value(request, "backend"),
        scoring_mode=_query_value(request, "scoring_mode"),
        status=_query_value(request, "status"),
        time_range=_query_value(request, "time_range"),
        scenario=_query_value(request, "scenario"),
        run_id=_query_value(request, "run_id"),
        lang=_query_value(request, "lang"),
    )


@router.get("/runs", response_class=HTMLResponse)
async def runs_index(
    request: Request,
    experiment: str = "",
    stage: str = "",
    backend: str = "",
    scoring_mode: str = "",
    status: str = "",
    time_range: str = "",
    scenario: str = "",
    run_id: str = "",
    lang: str = "",
) -> HTMLResponse:
    locale = _current_locale(request, lang)
    ui = get_ui_text(locale)
    service = getattr(request.app.state, "web_index_service", None)
    snapshot = service.current_snapshot() if service is not None else None
    runs = localize_runs(snapshot.runs if snapshot is not None else [], locale)
    context = build_runs_page_context(
        runs=runs,
        last_indexed_at=snapshot.display_label(locale) if snapshot is not None else ui["snapshot"]["no_index"],
        locale=locale,
        experiment=experiment,
        stage=stage,
        backend=backend,
        scoring_mode=scoring_mode,
        status=status,
        time_range=time_range,
        scenario=scenario,
        selected_run_id=run_id,
    )
    return request.app.state.templates.TemplateResponse(
        request,
        "runs/index.html",
        {
            "page": context,
            "ui": ui,
            "locale": locale,
        },
    )


@router.get("/runs/{run_path:path}/export")
async def run_detail_export(
    request: Request,
    run_path: str,
    format: str = "csv",
    lang: str = "",
) -> Response:
    _require_csv_format(format)
    locale = _current_locale(request, lang)
    ui = get_ui_text(locale)
    snapshot, run = _resolve_snapshot_run(request, run_path, ui)
    return _csv_download_response(
        content=build_run_summary_csv(run=localize_run_summary(run, locale), failures=snapshot.failures),
        filename=f"run-summary-{run.run_id}.csv",
    )


@router.get("/runs/{run_path:path}", response_class=HTMLResponse)
async def run_detail(
    request: Request,
    run_path: str,
    lang: str = "",
) -> HTMLResponse:
    locale = _current_locale(request, lang)
    ui = get_ui_text(locale)
    snapshot, run = _resolve_snapshot_run(request, run_path, ui)

    run_dir = Path(run.run_dir)
    bundle = load_run_bundle(run_dir)
    report = validate_run_bundle(bundle)
    failure_report = collect_failure_records(run_dir)
    localized_run = localize_run_summary(run, locale)
    context = build_run_detail_page_context(
        run=localized_run,
        report=report,
        failure_report=failure_report,
        last_indexed_at=snapshot.display_label(locale),
        locale=locale,
    )
    return request.app.state.templates.TemplateResponse(
        request,
        "runs/detail.html",
        {
            "page": context,
            "ui": ui,
            "locale": locale,
        },
    )


@router.get("/failures", response_class=HTMLResponse)
async def failures_index(
    request: Request,
    run_path: str = "",
    stage: str = "",
    failure_kind: str = "",
    reason: str = "",
    error_type: str = "",
    lang: str = "",
) -> HTMLResponse:
    locale = _current_locale(request, lang)
    ui = get_ui_text(locale)
    service = getattr(request.app.state, "web_index_service", None)
    snapshot = service.current_snapshot() if service is not None else None
    context = build_failures_page_context(
        runs=snapshot.runs if snapshot is not None else [],
        failures=snapshot.failures if snapshot is not None else [],
        last_indexed_at=snapshot.display_label(locale) if snapshot is not None else ui["snapshot"]["no_index"],
        locale=locale,
        run_path=run_path,
        stage=stage,
        failure_kind=failure_kind,
        reason=reason,
        error_type=error_type,
    )
    return request.app.state.templates.TemplateResponse(
        request,
        "failures/index.html",
        {
            "page": context,
            "ui": ui,
            "locale": locale,
        },
    )


@router.get("/failures/export")
async def failures_export(
    request: Request,
    run_path: str = "",
    stage: str = "",
    failure_kind: str = "",
    reason: str = "",
    error_type: str = "",
    format: str = "csv",
    lang: str = "",
) -> Response:
    _require_csv_format(format)
    locale = _current_locale(request, lang)
    service = getattr(request.app.state, "web_index_service", None)
    snapshot = service.current_snapshot() if service is not None else None
    page_context = build_failures_page_context(
        runs=snapshot.runs if snapshot is not None else [],
        failures=snapshot.failures if snapshot is not None else [],
        last_indexed_at=snapshot.display_label(locale) if snapshot is not None else "",
        locale=locale,
        run_path=run_path,
        stage=stage,
        failure_kind=failure_kind,
        reason=reason,
        error_type=error_type,
    )
    records = filter_failure_index_records(
        failures=snapshot.failures if snapshot is not None else [],
        filters=page_context.filters,
    )
    return _csv_download_response(
        content=build_failures_csv(records),
        filename="failures.csv",
    )


@router.get("/compare/export")
async def compare_export(
    request: Request,
    run_path: list[str] = Query(default=[]),
    format: str = "csv",
    lang: str = "",
) -> Response:
    _require_csv_format(format)
    locale = _current_locale(request, lang)
    service = getattr(request.app.state, "web_index_service", None)
    snapshot = service.current_snapshot() if service is not None else None
    runs = snapshot.runs if snapshot is not None else []
    selected_paths = [path for path in run_path if path]
    selected_runs = [localize_run_summary(run, locale) for run in runs if run.run_path in selected_paths]
    if len(selected_runs) < 2:
        raise HTTPException(status_code=400, detail="Compare export requires at least 2 runs.")
    rows = build_compare_rows(selected_runs=selected_runs, failures=snapshot.failures if snapshot is not None else [])
    return _csv_download_response(
        content=build_compare_csv(selected_runs=selected_runs, rows=rows),
        filename="compare.csv",
    )


@router.get("/compare", response_class=HTMLResponse)
async def compare_index(
    request: Request,
    run_path: list[str] = Query(default=[]),
    lang: str = "",
) -> HTMLResponse:
    locale = _current_locale(request, lang)
    ui = get_ui_text(locale)
    service = getattr(request.app.state, "web_index_service", None)
    snapshot = service.current_snapshot() if service is not None else None
    context = build_compare_page_context(
        runs=snapshot.runs if snapshot is not None else [],
        failures=snapshot.failures if snapshot is not None else [],
        last_indexed_at=snapshot.display_label(locale) if snapshot is not None else ui["snapshot"]["no_index"],
        locale=locale,
        run_paths=run_path,
    )
    return request.app.state.templates.TemplateResponse(
        request,
        "compare/index.html",
        {
            "page": context,
            "ui": ui,
            "locale": locale,
        },
    )


@router.get("/reviews/export")
async def reviews_export(
    request: Request,
    run_path: str = "",
    review_status: str = "",
    queued_for_review: str = "",
    bookmarked: str = "",
    tag: str = "",
    q: str = "",
    format: str = "csv",
    lang: str = "",
) -> Response:
    _require_csv_format(format)
    locale = _current_locale(request, lang)
    service = getattr(request.app.state, "web_index_service", None)
    snapshot = service.current_snapshot() if service is not None else None
    review_store = getattr(request.app.state, "review_store", None)
    filters_context = build_reviews_page_context(
        runs=snapshot.runs if snapshot is not None else [],
        samples=snapshot.samples if snapshot is not None else [],
        review_records=review_store.list_records() if review_store is not None else [],
        last_indexed_at=snapshot.display_label(locale) if snapshot is not None else "",
        locale=locale,
        run_path=run_path,
        review_status=review_status,
        queued_for_review=queued_for_review,
        bookmarked=bookmarked,
        tag=tag,
        q=q,
        page=1,
        page_size=50,
    )
    sample_rows = build_review_sample_views(
        samples=snapshot.samples if snapshot is not None else [],
        review_records=review_store.list_records() if review_store is not None else [],
        locale=locale,
    )
    filtered_rows, _ = filter_review_sample_views(records=sample_rows, filters=filters_context.filters, locale=locale)
    return _csv_download_response(
        content=build_reviews_csv(filtered_rows),
        filename="reviews.csv",
    )


@router.get("/reviews", response_class=HTMLResponse)
async def reviews_index(
    request: Request,
    run_path: str = "",
    review_status: str = "",
    queued_for_review: str = "",
    bookmarked: str = "",
    tag: str = "",
    q: str = "",
    page: int = 1,
    page_size: int = 50,
    lang: str = "",
) -> HTMLResponse:
    locale = _current_locale(request, lang)
    ui = get_ui_text(locale)
    service = getattr(request.app.state, "web_index_service", None)
    snapshot = service.current_snapshot() if service is not None else None
    review_store = getattr(request.app.state, "review_store", None)
    context = build_reviews_page_context(
        runs=snapshot.runs if snapshot is not None else [],
        samples=snapshot.samples if snapshot is not None else [],
        review_records=review_store.list_records() if review_store is not None else [],
        last_indexed_at=snapshot.display_label(locale) if snapshot is not None else ui["snapshot"]["no_index"],
        locale=locale,
        run_path=run_path,
        review_status=review_status,
        queued_for_review=queued_for_review,
        bookmarked=bookmarked,
        tag=tag,
        q=q,
        page=page,
        page_size=page_size,
    )
    return request.app.state.templates.TemplateResponse(
        request,
        "reviews/index.html",
        {
            "page": context,
            "ui": ui,
            "locale": locale,
        },
    )


@router.post("/reviews/quick-update")
async def reviews_quick_update(
    request: Request,
    run_path: str = Form(...),
    sample_key: str = Form(...),
    review_status: str = Form(""),
    bookmarked: str | None = Form(None),
    queued_for_review: str | None = Form(None),
    lang: str = Form(""),
    run_path_filter: str = Form(""),
    review_status_filter: str = Form(""),
    queued_for_review_filter: str = Form(""),
    bookmarked_filter: str = Form(""),
    tag_filter: str = Form(""),
    q_filter: str = Form(""),
    page: int = Form(1),
    page_size: int = Form(50),
) -> RedirectResponse:
    locale = _current_locale(request, lang)
    review_store = getattr(request.app.state, "review_store")
    review_store.quick_update(
        run_path=run_path,
        sample_key=sample_key,
        review_status=review_status,
        bookmarked=bookmarked is not None,
        queued_for_review=queued_for_review is not None,
    )
    filters = ReviewsFilterState(
        run_path=run_path_filter.strip(),
        review_status=review_status_filter.strip(),
        queued_for_review=queued_for_review_filter.strip(),
        bookmarked=bookmarked_filter.strip(),
        tag=tag_filter.strip(),
        q=q_filter.strip(),
        page=max(int(page or 1), 1),
        page_size=min(max(int(page_size or 50), 1), 100),
    )
    return RedirectResponse(
        url=f"/reviews?{_reviews_query_string(filters=filters, locale=locale, page=filters.page, page_size=filters.page_size)}",
        status_code=303,
    )


@router.get("/sample-review", response_class=HTMLResponse)
async def sample_review_index(
    request: Request,
    run_path: str = "",
    sample_key: str = "",
    frame: int = 0,
    lang: str = "",
) -> HTMLResponse:
    locale = _current_locale(request, lang)
    ui = get_ui_text(locale)
    service = getattr(request.app.state, "web_index_service", None)
    snapshot = service.current_snapshot() if service is not None else None
    runs = snapshot.runs if snapshot is not None else []
    selected_run = next((item for item in runs if item.run_path == run_path), None) if run_path else None
    sample_option_views = (
        [FailureRunOption(value=item.sample_key, label=item.sample_key) for item in sample_options(Path(selected_run.run_dir))]
        if selected_run is not None
        else []
    )
    if not run_path or not sample_key:
        context = build_sample_review_page_context(
            runs=runs,
            last_indexed_at=snapshot.display_label(locale) if snapshot is not None else ui["snapshot"]["no_index"],
            locale=locale,
            run_path=run_path,
            sample_key=sample_key,
            frame=frame,
            sample_options=sample_option_views,
            run=localize_run_summary(selected_run, locale) if selected_run is not None else None,
            review_status_options=list(REVIEW_STATUS_OPTIONS),
        )
        return request.app.state.templates.TemplateResponse(
            request,
            "sample_review/index.html",
            {"page": context, "ui": ui, "locale": locale},
        )
    if selected_run is None:
        raise HTTPException(status_code=404, detail=ui["detail"]["not_found"])

    review_store = getattr(request.app.state, "review_store")
    review_record = review_store.get(run_path, sample_key)
    try:
        review_data = load_sample_review_data(
            run_dir=Path(selected_run.run_dir),
            sample_key=sample_key,
            frame=frame,
            review_record=review_record,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    warning_map = {
        "frame_dir_missing": ui["sample_review_page"]["warning_frame_dir_missing"],
        "stage1_missing": ui["sample_review_page"]["warning_stage1_missing"],
        "mask_missing": ui["sample_review_page"]["warning_mask_missing"],
    }
    current_frame_name = (
        review_data.frame_paths[review_data.current_frame].stem
        if review_data.frame_paths
        else ""
    )
    preview = SampleReviewPreview(
        current_frame=review_data.current_frame,
        frame_count=len(review_data.frame_paths),
        frame_name=current_frame_name,
        frame_href=(
            f"/sample-review/frame?run_path={quote(run_path, safe='')}&sample_key={quote(sample_key, safe='')}"
            f"&frame={review_data.current_frame}&lang={locale}"
        ),
        overlay_href=(
            f"/sample-review/mask-overlay?run_path={quote(run_path, safe='')}&sample_key={quote(sample_key, safe='')}"
            f"&frame={review_data.current_frame}&lang={locale}"
        ),
        previous_frame_href=(
            f"/sample-review?run_path={quote(run_path, safe='')}&sample_key={quote(sample_key, safe='')}"
            f"&frame={max(review_data.current_frame - 1, 0)}&lang={locale}"
            if review_data.frame_paths
            else ""
        ),
        next_frame_href=(
            f"/sample-review?run_path={quote(run_path, safe='')}&sample_key={quote(sample_key, safe='')}"
            f"&frame={min(review_data.current_frame + 1, max(len(review_data.frame_paths) - 1, 0))}&lang={locale}"
            if review_data.frame_paths
            else ""
        ),
    )
    failure_records = [
        FailureRecordView(
            sample_key=str(item.get("sample_key") or ""),
            stage=str(item.get("stage") or ""),
            failure_kind=str(item.get("failure_kind") or ""),
            reason=str(item.get("reason") or ""),
            error_type=str(item.get("error_type") or ""),
            error_message=str(item.get("error_message") or ""),
            source=str(item.get("source") or ""),
        )
        for item in review_data.failure_records
    ]
    context = build_sample_review_page_context(
        runs=runs,
        last_indexed_at=snapshot.display_label(locale) if snapshot is not None else ui["snapshot"]["no_index"],
        locale=locale,
        run_path=run_path,
        sample_key=sample_key,
        frame=review_data.current_frame,
        sample_options=sample_option_views,
        run=localize_run_summary(selected_run, locale),
        dataset=review_data.sample.dataset,
        video=review_data.sample.video,
        exp_id=review_data.sample.exp_id,
        sentence=review_data.sample.sentence,
        metrics_rows=[
            CountView(label="J", value=f"{review_data.metrics['J']:.3f}"),
            CountView(label="F", value=f"{review_data.metrics['F']:.3f}"),
            CountView(label="J&F", value=f"{review_data.metrics['J&F']:.3f}"),
        ],
        stage1_clauses=review_data.stage1_summary.clauses if review_data.stage1_summary else [],
        stage1_frame_indices=review_data.stage1_summary.frame_indices if review_data.stage1_summary else [],
        stage1_selected_clip_indices=review_data.stage1_summary.selected_clip_indices if review_data.stage1_summary else [],
        stage1_candidate_windows=[
            ", ".join(str(value) for value in window)
            for window in (review_data.stage1_summary.candidate_windows if review_data.stage1_summary else [])
        ],
        preview=preview,
        log_entries=[str(entry) for entry in review_data.log_entries],
        failure_records=failure_records,
        warnings=[warning_map.get(item, item) for item in review_data.warnings],
        previous_sample_href=(
            f"/sample-review?run_path={quote(run_path, safe='')}&sample_key={quote(review_data.previous_sample_key, safe='')}&lang={locale}"
            if review_data.previous_sample_key
            else ""
        ),
        next_sample_href=(
            f"/sample-review?run_path={quote(run_path, safe='')}&sample_key={quote(review_data.next_sample_key, safe='')}&lang={locale}"
            if review_data.next_sample_key
            else ""
        ),
        review_status=review_data.review_record.review_status,
        review_status_options=list(REVIEW_STATUS_OPTIONS),
        tags_text=", ".join(review_data.review_record.tags),
        note=review_data.review_record.note,
        bookmarked=review_data.review_record.bookmarked,
        queued_for_review=review_data.review_record.queued_for_review,
        review_updated_at=review_data.review_record.updated_at,
    )
    return request.app.state.templates.TemplateResponse(
        request,
        "sample_review/index.html",
        {"page": context, "ui": ui, "locale": locale},
    )


@router.post("/sample-review/review")
async def sample_review_save(
    request: Request,
    run_path: str = Form(...),
    sample_key: str = Form(...),
    lang: str = Form(""),
    review_status: str = Form(""),
    tags: str = Form(""),
    note: str = Form(""),
    bookmarked: str | None = Form(None),
    queued_for_review: str | None = Form(None),
) -> RedirectResponse:
    locale = _current_locale(request, lang)
    review_store = getattr(request.app.state, "review_store")
    review_store.upsert(
        run_path=run_path,
        sample_key=sample_key,
        review_status=review_status,
        tags=[item.strip() for item in tags.split(",") if item.strip()],
        note=note,
        bookmarked=bookmarked is not None,
        queued_for_review=queued_for_review is not None,
    )
    return RedirectResponse(
        url=(
            f"/sample-review?run_path={quote(run_path, safe='')}&sample_key={quote(sample_key, safe='')}&lang={locale}"
        ),
        status_code=303,
    )


@router.get("/sample-review/frame")
async def sample_review_frame(
    request: Request,
    run_path: str,
    sample_key: str,
    frame: int = 0,
) -> FileResponse:
    ui = get_ui_text(_current_locale(request))
    _, run = _resolve_snapshot_run(request, run_path, ui)
    try:
        frame_path = resolve_frame_path(run_dir=Path(run.run_dir), sample_key=sample_key, frame=frame)
    except (KeyError, IndexError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(frame_path)


@router.get("/sample-review/mask-overlay")
async def sample_review_mask_overlay(
    request: Request,
    run_path: str,
    sample_key: str,
    frame: int = 0,
) -> Response:
    ui = get_ui_text(_current_locale(request))
    _, run = _resolve_snapshot_run(request, run_path, ui)
    try:
        payload = render_mask_overlay(run_dir=Path(run.run_dir), sample_key=sample_key, frame=frame)
    except (KeyError, IndexError, FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(content=payload, media_type="image/png")
