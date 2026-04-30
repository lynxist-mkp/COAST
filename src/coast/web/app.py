from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .indexing import WebRunIndexService
from .review_store import SQLiteReviewStore
from .routes import router

PACKAGE_ROOT = Path(__file__).resolve().parent


def _build_lifespan(service: WebRunIndexService):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        service.initialize()
        refresh_task = None
        if service.output_root is not None and service.refresh_interval_seconds > 0:
            refresh_task = asyncio.create_task(service.refresh_forever())
        try:
            yield
        finally:
            if refresh_task is not None:
                refresh_task.cancel()
                with suppress(asyncio.CancelledError):
                    await refresh_task

    return lifespan


def create_app(
    *,
    output_root: Path | str | None = None,
    cache_root: Path | str | None = None,
    refresh_interval_seconds: float = 60.0,
) -> FastAPI:
    service = WebRunIndexService.from_environment(
        output_root=output_root,
        cache_root=cache_root,
        refresh_interval_seconds=refresh_interval_seconds,
    )
    cache_path = Path(cache_root).expanduser() if cache_root else service.cache_root
    review_store = SQLiteReviewStore(cache_path / "app-data" / "reviews.sqlite3")
    app = FastAPI(title="COAST Web", version="0.1.0", lifespan=_build_lifespan(service))
    app.state.web_index_service = service
    app.state.review_store = review_store
    app.state.templates = Jinja2Templates(directory=str(PACKAGE_ROOT / "templates"))
    app.mount("/static", StaticFiles(directory=str(PACKAGE_ROOT / "static")), name="static")
    app.include_router(router)
    return app


app = create_app()
