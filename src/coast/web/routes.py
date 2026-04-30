from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi import Query
from fastapi.responses import HTMLResponse
from fastapi import HTTPException

from coast.reports.failures import collect_failure_records
from coast.reports.run_validation import load_run_bundle, validate_run_bundle

from .i18n import get_ui_text, normalize_locale
from .viewmodels import (
    build_compare_page_context,
    build_failures_page_context,
    build_run_detail_page_context,
    build_runs_page_context,
    localize_run_summary,
    localize_runs,
)

router = APIRouter()


def _query_value(request: Request, name: str, default: str = "") -> str:
    return str(request.query_params.get(name, default) or default)


def _current_locale(request: Request, explicit: str = "") -> str:
    return normalize_locale(explicit or _query_value(request, "lang"))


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


@router.get("/runs/{run_path:path}", response_class=HTMLResponse)
async def run_detail(
    request: Request,
    run_path: str,
    lang: str = "",
) -> HTMLResponse:
    locale = _current_locale(request, lang)
    ui = get_ui_text(locale)
    service = getattr(request.app.state, "web_index_service", None)
    snapshot = service.current_snapshot() if service is not None else None
    if snapshot is None:
        raise HTTPException(status_code=404, detail=ui["detail"]["not_found"])

    run = next((item for item in snapshot.runs if item.run_path == run_path), None)
    if run is None:
        raise HTTPException(status_code=404, detail=ui["detail"]["not_found"])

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
