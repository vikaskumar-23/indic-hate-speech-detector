"""FastAPI app: the prediction and YouTube scan API, plus the built React app.

uv run uvicorn app.main:create_app --factory --port 8102
"""

import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException

from app.config import Settings
from app.errors import ApiError
from app.examples import EXAMPLE_COMMENTS
from app.examples import NOTE as EXAMPLES_NOTE
from app.model import Classifier, OnnxClassifier
from app.scan_limits import ScanBudget, ScanCache
from app.schemas import (
    HealthResponse,
    PredictRequest,
    PredictResponse,
    YouTubeRequest,
    YouTubeResponse,
)
from app.service import classify, scan_response
from app.youtube import YouTubeClient, extract_video_id

logger = logging.getLogger("indic_hate_api")


def _load_classifier(settings: Settings) -> Classifier | None:
    if not (settings.model_dir / "model.onnx").exists():
        logger.warning("No model in %s; prediction routes will return 503", settings.model_dir)
        return None
    return OnnxClassifier(settings.model_dir, settings.onnx_threads)


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text("utf-8")) if path.exists() else None


def get_classifier(request: Request) -> Classifier:
    classifier = request.app.state.classifier
    if classifier is None:
        raise ApiError("MODEL_UNAVAILABLE")
    return classifier


def get_youtube(request: Request) -> YouTubeClient:
    return YouTubeClient(request.app.state.settings.youtube_api_key, request.app.state.http)


ClassifierDep = Annotated[Classifier, Depends(get_classifier)]
YouTubeDep = Annotated[YouTubeClient, Depends(get_youtube)]


# Sent in place of a script that a newer build removed. Only a page from the older build asks for
# it, and without an answer that page stays blank. The time stops a reload loop.
_RELOAD_SCRIPT = """
const last = Number(sessionStorage.getItem('reloaded-at'))
if (Date.now() - last > 10000) {
  sessionStorage.setItem('reloaded-at', String(Date.now()))
  location.reload()
}
"""


class _HashedAssets(StaticFiles):
    """Vite puts a content hash in every asset name, so a file never changes: cache it for good."""

    async def get_response(self, path, scope):
        try:
            return await super().get_response(path, scope)
        except HTTPException as error:
            if error.status_code != 404 or not path.endswith(".js"):
                raise
            headers = {"Cache-Control": "no-store"}
            return Response(_RELOAD_SCRIPT, media_type="text/javascript", headers=headers)

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": "frame-ancestors 'none'",
    "Referrer-Policy": "strict-origin-when-cross-origin",
}

# The page itself must be revalidated, or a browser keeps an old index.html that points at
# asset files a new deploy has removed, and shows a blank page.
_PAGE_HEADERS = {"Cache-Control": "no-cache"}


def _page(index: Path) -> Response:
    # Not a FileResponse: its ETag and Last-Modified come from the file's date and size. Vercel
    # dates every file 2018 and a new build has the same size, so browsers kept the old page.
    return Response(index.read_bytes(), media_type="text/html", headers=_PAGE_HEADERS)


def _mount_web(app: FastAPI, dist: Path) -> None:
    app.mount("/assets", _HashedAssets(directory=dist / "assets"), name="assets")
    index = dist / "index.html"

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> Response:
        if path == "api" or path.startswith("api/"):
            raise ApiError("NOT_FOUND")
        try:
            file = (dist / path).resolve()
        except (OSError, ValueError):  # e.g. a NUL byte in the path
            return _page(index)
        if path and file.is_file() and file.is_relative_to(dist.resolve()):
            return FileResponse(file)
        return _page(index)


def _client_id(request: Request) -> str:
    # shortcut: trusts the first X-Forwarded-For hop, which a client can set itself on a host
    # that does not overwrite it; the daily cap in ScanBudget is the hard limit on quota use.
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    return forwarded or (request.client.host if request.client else "unknown")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield
        app.state.http.close()

    app = FastAPI(
        title="Indic Hate Speech Detector API",
        version="1.0.0",
        lifespan=lifespan,
        description="Hate/offensive speech scores for English, Hindi, Marathi and Bengali.",
    )
    app.state.settings = settings
    app.state.classifier = _load_classifier(settings)
    app.state.http = httpx.Client()
    app.state.scan_cache = ScanCache(settings.scan_cache_seconds)
    app.state.examples = None  # scored on first request, then reused
    app.state.scan_budget = ScanBudget(
        settings.scans_per_client, settings.scan_window_seconds, settings.comments_per_day
    )
    reports = settings.reports_dir
    app.state.model_card = {
        "metrics": _read_json(reports / "metrics.json"),
        "parity": _read_json(reports / "parity.json"),
        "split_report": _read_json(reports / "data" / "split_report_v2.json"),
        "hindi_audit": _read_json(reports / "data" / "hindi_audit.json"),
        "threshold_sensitivity": _read_json(reports / "threshold_sensitivity.json"),
    }
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.update(_SECURITY_HEADERS)
        return response

    @app.exception_handler(ApiError)
    async def api_error(_: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(exc.body(), status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        details = "; ".join(
            f"{'.'.join(str(part) for part in e['loc'][1:])}: {e['msg']}" for e in exc.errors()[:3]
        )
        return JSONResponse(ApiError("INVALID_REQUEST", details).body(), status_code=422)

    @app.get("/health")
    async def health(request: Request) -> HealthResponse:
        classifier = request.app.state.classifier
        return HealthResponse(
            status="ok" if classifier else "degraded",
            model_version=classifier.version if classifier else None,
        )

    @app.post("/api/predict")
    def predict(
        body: PredictRequest, request: Request, classifier: ClassifierDep
    ) -> PredictResponse:
        deadline = time.perf_counter() + request.app.state.settings.scan_time_budget_seconds
        return PredictResponse(
            results=classify(body.texts, classifier, deadline),
            model_version=classifier.version,
            threshold=classifier.threshold,
        )

    @app.post("/api/youtube")
    def youtube(
        body: YouTubeRequest, request: Request, classifier: ClassifierDep, client: YouTubeDep
    ) -> YouTubeResponse:
        video_id = extract_video_id(body.url)
        settings: Settings = request.app.state.settings
        # The clock starts here: the host's limit also counts the fetch.
        deadline = time.perf_counter() + settings.scan_time_budget_seconds
        cache: ScanCache = request.app.state.scan_cache
        key = (video_id, body.max_comments, classifier.version)
        if cached := cache.get(key):
            return cached.model_copy(update={"cached": True})
        budget: ScanBudget = request.app.state.scan_budget
        day = budget.spend(_client_id(request), body.max_comments)
        scored = 0
        try:
            started = time.perf_counter()
            video = client.fetch(video_id, body.max_comments)
            fetch_ms = round((time.perf_counter() - started) * 1000)
            left = deadline - time.perf_counter()
            response = scan_response(video, classifier, fetch_ms, left, settings.scan_chunk_size)
            scored = response.summary.total - response.summary.no_text_count
        finally:
            budget.refund(day, body.max_comments - scored)
        if not response.stopped_early:  # a partial scan is not worth keeping
            cache.put(key, response)
        logger.info(
            "scanned %s: %d comments, %d flagged, fetch %d ms, inference %d ms",
            video_id,
            response.summary.total,
            response.summary.hate_count,
            response.summary.fetch_ms,
            response.summary.inference_ms,
        )
        return response

    @app.get("/api/examples")
    def examples(request: Request, classifier: ClassifierDep) -> dict:
        cached = request.app.state.examples
        if cached is None or cached["model_version"] != classifier.version:
            cached = {
                "results": [p.model_dump() for p in classify(EXAMPLE_COMMENTS, classifier)],
                "model_version": classifier.version,
                "threshold": classifier.threshold,
                "note": EXAMPLES_NOTE,
            }
            request.app.state.examples = cached
        return cached

    @app.get("/api/model-card")
    def model_card(request: Request) -> dict:
        return request.app.state.model_card

    dist = settings.web_dist_dir
    if dist and (dist / "index.html").exists():
        _mount_web(app, dist)
    return app
