"""FastAPI service for the ``proj-v1`` retrieval index and the grounded QA layer.

Run
---
    $env:QDRANT_LOCAL_PATH = "data/qdrant_local"   # embedded store, as in load_qdrant.py
    .venv\\Scripts\\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 7860

Qdrant target resolution is exactly ``src.index.load_qdrant.resolve_targets``:
``QDRANT_LOCAL_PATH`` -> embedded store, otherwise ``QDRANT_URL``/
``QDRANT_API_KEY``, with optional ``QDRANT_CLOUD_URL``/``QDRANT_CLOUD_API_KEY``
and ``QDRANT_PRIORITY=cloud``.

Surface
-------
    GET  /                            product UI (built TypeScript app at app/static/index.html)
    GET  /assets/*                   built frontend assets (JS, CSS, fonts)
    GET  /api/status                  index/provider status for the UI footer
    GET  /api/studies                 dropdown data for dataset studies
    GET  /api/studies/{study_id}      dataset labels, report and images
    POST /api/search/study            {"study_id": ..., "k": 10}
    POST /api/search/images           multipart ``files`` (1-2) + ``k``
    GET  /api/images/{image_id}       dataset image file
    POST /api/ask                     grounded QA (question, optional images/study_id)
    POST /api/ask/stream              same input, Server-Sent Events token stream
    GET  /api/ask/confidence/{id}     poll a background RAGAS confidence job

Test-only surface (responses carry ``X-Test-Only: true``):
    GET  /test/         manual diagnostics page (app/static/test/index.html)
    GET  /test/health   index/provider diagnostics read by that page

``ENABLE_TEST_UI=false`` makes every ``/test/*`` route return 404; the product
UI at ``/`` and all ``/api/*`` routes are unaffected.  When ``APP_API_KEY`` is
set, ``/api/*`` and ``/test/health`` require ``X-API-Key``; expensive retrieval
and QA routes are rate-limited per client IP (see ``app/security.py``).

Every response carries ``X-Request-ID`` (an incoming header is reused when it
is a short safe token) and writes one JSON line to ``logs/access.jsonl``; the
same request id is written to ``logs/rag.jsonl`` for each answer.

``/api/ask/stream`` emits ``text/event-stream`` events ``sections``, ``start``,
``token`` and ``final``; concatenating the ``token`` payloads reproduces the
``final`` answer.  The product UI consumes this stream and falls back to
``POST /api/ask`` if the stream cannot be read.

The API never predicts labels for the query.  For a dataset study it shows the
study's *dataset* labels (IU X-Ray annotations) for comparison; for an upload it
shows nothing but the retrieved cases.
"""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from functools import lru_cache, partial
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    RedirectResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

import src.search as search_mod
from app.observability import (  # noqa: I001 - ruff isort groups local package first
    SKIP_ACCESS_LOG_PATHS,
    utc_timestamp,
    write_access_record,
)
from app.security import (
    enforce_query_rate_limit,
    env_flag,
    extract_client_ip,
    get_cors_origins,
    validate_security_startup,
    verify_api_key,
)
from src.rag import config as rag_config
from src.rag.corpus import (
    RagCorpus,
    StudyMeta,
    study_ids_sorted,
)
from src.rag.corpus import get_corpus as get_rag_corpus
from src.rag.generate import llm_status
from src.rag.jobs import get as get_confidence_job
from src.rag.jobs import status as confidence_job_status
from src.rag.pipeline import ask as rag_ask
from src.rag.pipeline import ask_stream as rag_ask_stream
from src.rag.rerank import rerank_status
from src.trace import (
    current_request_id,
    reset_request_id,
    resolve_request_id,
    set_request_id,
)

logger = logging.getLogger("thoraxrag.api")

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
UI_PAGE_PATH = APP_DIR / "static" / "index.html"
TEST_PAGE_PATH = APP_DIR / "static" / "test" / "index.html"
ASSETS_DIR = APP_DIR / "static" / "assets"
DATA_ROOT = ROOT / "data"
PROJECTION_CSV = ROOT / "results" / "projection.csv"

# The only test-only routes: the manual diagnostics page and the diagnostics it reads.
TEST_ONLY_PATHS = frozenset({"/test", "/test/", "/test/health"})

TEST_ONLY_NOTE = (
    "Test-only: GET /test/ is the manual diagnostics page and GET /test/health "
    "is its diagnostics. The product UI at GET / and every /api/ route are the "
    "normal product surface and are not test-only."
)

MAX_UPLOADS = 2
RAG_MAX_UPLOADS = 2
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
Image.MAX_IMAGE_PIXELS = 40_000_000
@lru_cache(maxsize=1)
def _image_path_lookup() -> dict[str, Path]:
    """``image_id`` -> path, for serving dataset images.

    The study corpus is owned by ``src.rag.corpus``; the app reuses it instead of
    loading the parquet tables a second time.
    """
    return {
        image.image_id: image.path
        for study in get_rag_corpus().studies.values()
        for image in study.images
    }


@lru_cache(maxsize=1)
def get_label_share_stats() -> dict[str, object] | None:
    """Per-finding top-10 label-sharing rate and its prevalence chance baseline.

    The footer reads this as: for a query showing finding L, on average ``share``
    of the top 10 results also carry L, against a chance rate of ``chance``.
    Both numbers come from ``results/projection.csv``.  The macro P@10 is the
    evaluated ``supervised_projection`` value.  That file does not store a
    chance row, so chance is computed from the same file's per-label query
    counts: for each label, the expected share of a random 10-case ranking that
    carries the label is ``(n_queries - 1) / (N - 1)`` (the query itself is not
    a candidate); the macro is the unweighted mean over the 17 labels.
    """
    if not PROJECTION_CSV.is_file():
        logger.warning("label-share stats unavailable: %s is missing", PROJECTION_CSV)
        return None
    try:
        frame = pd.read_csv(PROJECTION_CSV)
        macro = frame[
            (frame["label"] == "macro_all_17")
            & (frame["method"] == "supervised_projection")
            & (frame["metric"] == "precision@10")
        ]
        per_label = frame[
            (frame["method"] == "supervised_projection")
            & (frame["metric"] == "precision@10")
            & (~frame["label"].isin(["macro_all_17", "macro_rarest8"]))
        ]
        if macro.empty or per_label.empty:
            raise ValueError("expected supervised_projection precision@10 rows")
        n_queries = int(macro.iloc[0]["n_queries"])
        if n_queries < 2:
            raise ValueError(f"not enough queries for a chance baseline: {n_queries}")
        share = float(macro.iloc[0]["value"])
        chance = float(
            ((per_label["n_queries"].astype(float) - 1.0) / (n_queries - 1.0)).mean()
        )
    except Exception:  # noqa: BLE001 - stats are informative, not required
        logger.exception("could not read label-share stats from %s", PROJECTION_CSV)
        return None
    return {
        "share": share,
        "chance": chance,
        "n_labels": int(per_label["label"].nunique()),
        "n_queries": n_queries,
        "method": "supervised_projection",
        "metric": "precision@10",
        "source": "results/projection.csv",
    }


def _public_images(study: StudyMeta) -> list[dict[str, object]]:
    return [
        {
            "image_id": image.image_id,
            "view": image.view,
            "url": f"/api/images/{image.image_id}",
        }
        for image in study.images
    ]


def _public_study(study: StudyMeta) -> dict[str, object]:
    """Study response without filesystem paths."""
    return {
        "study_id": study.study_id,
        "fold": study.fold,
        "labels": list(study.labels),
        "findings": study.findings,
        "impression": study.impression,
        "images": _public_images(study),
    }


def _result_card(
    item: dict[str, object],
    corpus: RagCorpus,
    query_labels: list[str] | None = None,
) -> dict[str, object]:
    study = corpus.studies.get(str(item["study_id"]))
    images = _public_images(study) if study is not None else []
    labels = [str(label) for label in item.get("labels", [])]
    shared = sorted(set(labels) & set(query_labels)) if query_labels is not None else []
    return {
        "study_id": item["study_id"],
        "score": round(float(item["score"]), 6),
        "labels": labels,
        "shared_labels": shared,
        "fold": item.get("fold"),
        "findings": item.get("findings", ""),
        "impression": item.get("impression", ""),
        "images": images,
    }


def _rag_public_section(section: dict, corpus: RagCorpus) -> dict:
    """Add image URLs and drop filesystem paths from a RAG section."""
    cases = []
    for case in section["cases"]:
        study = corpus.studies.get(str(case["study_id"]))
        images = _public_images(study) if study is not None else []
        cases.append(
            {
                "study_id": case["study_id"],
                "score": case["score"],
                "section": case["section"],
                "labels": case["labels"],
                "fold": case.get("fold"),
                "findings": case.get("findings", ""),
                "impression": case.get("impression", ""),
                "images": images,
            }
        )
    return {
        "section": section["section"],
        "title": section["title"],
        "n_cases": section["n_cases"],
        "cases": cases,
        "stats": section["stats"],
    }


def _target_description() -> str | None:
    """Describe the Qdrant target picked by src.search (single shared client)."""
    search_mod.get_client()
    state = search_mod._client_state
    if state is None:  # pragma: no cover - get_client() always sets it
        return None
    return state[1].describe()


async def _save_upload(upload: UploadFile, directory: Path, index: int) -> Path:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            400,
            f"unsupported file type for {upload.filename!r}; "
            f"allowed: {sorted(ALLOWED_SUFFIXES)}",
        )
    destination = directory / f"query_{index}{suffix}"
    size = 0
    with destination.open("wb") as handle:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    413,
                    f"{upload.filename!r} exceeds the "
                    f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit",
                )
            handle.write(chunk)
    if size == 0:
        raise HTTPException(400, f"{upload.filename!r} is empty")
    try:
        with Image.open(destination) as image:
            image.verify()
    except Exception as exc:  # noqa: BLE001 - any decode failure means bad input
        raise HTTPException(
            400, f"{upload.filename!r} is not a readable image: {exc}"
        ) from exc
    return destination


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load metadata, the projection bundle, Qdrant and BiomedCLIP once."""
    validate_security_startup()
    started = time.perf_counter()
    corpus = get_rag_corpus()
    logger.info(
        "Loaded %d indexed studies (%d total, %d without images)",
        corpus.n_studies,
        corpus.studies_total,
        corpus.studies_without_images,
    )
    bundle = search_mod.load_projection()
    search_mod.load_encoder()  # lazy-load BiomedCLIP exactly once
    client = search_mod.get_client()
    count = int(client.count(search_mod.COLLECTION_NAME, exact=True).count)
    target = _target_description()
    logger.info(
        "Qdrant target: %s | %s: %d points | index_version=%s",
        target,
        search_mod.COLLECTION_NAME,
        count,
        bundle["index_version"],
    )
    if count != corpus.n_studies:
        logger.warning(
            "collection/study mismatch: %s has %d points but the dropdown has "
            "%d studies",
            search_mod.COLLECTION_NAME,
            count,
            corpus.n_studies,
        )
    logger.info("API ready in %.1fs", time.perf_counter() - started)
    try:
        yield
    finally:
        search_mod.close_client()


app = FastAPI(
    title="ThoraxRAG API",
    version="0.1.0",
    description=(
        "Similar-case retrieval and grounded QA for chest radiographs, intended "
        "as supervised clinical decision support. Assistive only: every output "
        "requires expert review; not a cleared medical device. The product UI is "
        "served at /; only the diagnostics page and GET /test/health under /test/ "
        "are test-only (disabled with ENABLE_TEST_UI=false)."
    ),
    lifespan=lifespan,
)

# Hashed frontend bundles written by `npm run build` in frontend/ (Vite -> app/static).
if ASSETS_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")

_cors_origins = get_cors_origins()
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key"],
    )


@app.middleware("http")
async def test_only_headers(request, call_next):
    """Mark only the test-only routes; the product UI and /api/ are normal."""
    response = await call_next(request)
    if request.url.path in TEST_ONLY_PATHS:
        response.headers["X-Test-Only"] = "true"
        response.headers["X-Test-Only-Note"] = (
            "Manual diagnostics page and diagnostics; the /api/ routes and GET / "
            "are the normal product surface"
        )
        response.headers["Cache-Control"] = "no-store"
    return response


def _log_access(
    request,
    request_id: str,
    *,
    status: int,
    started: float,
    error: str | None = None,
) -> None:
    """Append one JSON access-log record (path only; never query/body text)."""
    path = request.url.path
    if path in SKIP_ACCESS_LOG_PATHS:
        return
    route = getattr(request.scope.get("route"), "path", path)
    record: dict[str, object] = {
        "timestamp": utc_timestamp(),
        "request_id": request_id,
        "method": request.method,
        "path": path,
        "route": route,
        "status": status,
        "duration_ms": round((time.perf_counter() - started) * 1000.0, 2),
        "client_ip": extract_client_ip(request),
    }
    if error:
        record["error"] = error
    write_access_record(record)


@app.middleware("http")
async def request_tracing(request, call_next):
    """Assign a request id, echo it on the response and write the access log."""
    request_id = resolve_request_id(request.headers.get("x-request-id"))
    token = set_request_id(request_id)
    started = time.perf_counter()
    try:
        try:
            response = await call_next(request)
        except Exception as exc:
            _log_access(
                request,
                request_id,
                status=500,
                started=started,
                error=type(exc).__name__,
            )
            raise
        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        response.headers["X-Request-ID"] = request_id
        response.headers["Server-Timing"] = f"app;dur={duration_ms}"
        _log_access(request, request_id, status=response.status_code, started=started)
        return response
    finally:
        reset_request_id(token)


class StudySearchRequest(BaseModel):
    study_id: str = Field(..., min_length=1, description="IU X-Ray study ID")
    k: int = Field(10, ge=1, le=50)


@app.get("/healthz", include_in_schema=False)
def healthz() -> dict[str, str]:
    """Minimal liveness probe with no internal diagnostics."""
    return {"status": "ok"}


def _html_page(path: Path, label: str) -> HTMLResponse:
    if not path.is_file():
        raise HTTPException(500, f"{label} page missing: {path}")
    return HTMLResponse(
        path.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-cache"},
    )


def _test_ui_enabled() -> bool:
    return env_flag("ENABLE_TEST_UI", default=True)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def root() -> HTMLResponse:
    """Product UI; not a test-only route and not gated by ENABLE_TEST_UI."""
    return _html_page(UI_PAGE_PATH, "UI")


@app.get("/test", include_in_schema=False)
def test_page_redirect() -> RedirectResponse:
    if not _test_ui_enabled():
        raise HTTPException(404, "Test UI is disabled in this environment")
    return RedirectResponse("/test/")


@app.get("/test/", response_class=HTMLResponse, include_in_schema=False)
def test_page() -> HTMLResponse:
    if not _test_ui_enabled():
        raise HTTPException(404, "Test UI is disabled in this environment")
    return _html_page(TEST_PAGE_PATH, "test")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    """Silence the browser's favicon request; the page uses an inline icon."""
    return Response(status_code=204)


def _index_status() -> dict[str, object]:
    """Target, index version, counts and provider status (shared by status routes)."""
    corpus = get_rag_corpus()
    bundle = search_mod.load_projection()
    client = search_mod.get_client()
    collection = client.get_collection(search_mod.COLLECTION_NAME)
    metadata = collection.config.metadata or {}
    vectors = collection.config.params.vectors
    count = int(client.count(search_mod.COLLECTION_NAME, exact=True).count)
    distance = str(getattr(vectors, "distance", "")).split(".")[-1].lower()
    target = _target_description()
    return {
        "qdrant_target": target,
        "qdrant_target_kind": (target or "").split(" ")[0] or None,
        "index_version": metadata.get("index_version") or bundle["index_version"],
        "bundle_index_version": bundle["index_version"],
        "collection": search_mod.COLLECTION_NAME,
        "dim": getattr(vectors, "size", None),
        "distance": distance,
        "points": count,
        "studies_in_dropdown": corpus.n_studies,
        "studies_total": corpus.studies_total,
        "studies_without_images": corpus.studies_without_images,
        "encoder_loaded": search_mod._encoder is not None,
        "sklearn_version": bundle["sklearn_version"],
        "created_at": bundle.get("created_at"),
        "label_share": get_label_share_stats(),
        "rag": {
            "enabled": True,
            "llm": llm_status(),
            "rerank": rerank_status(),
            "weak_text_threshold": rag_config.WEAK_TEXT_THRESHOLD,
            "confidence_mode": rag_config.RAG_CONFIDENCE_MODE,
            "confidence_async": rag_config.RAG_CONFIDENCE_ASYNC,
            "confidence_jobs": confidence_job_status(),
            "endpoint": "/api/ask",
        },
    }


@app.get("/api/status", dependencies=[Depends(verify_api_key)])
def api_status() -> dict[str, object]:
    """Index/provider status for the product UI footer (normal API route)."""
    return {
        "status": "ok",
        "request_id": current_request_id(),
        **_index_status(),
    }


@app.get("/test/health", dependencies=[Depends(verify_api_key)])
def health() -> dict[str, object]:
    """Test-only target, index version and counts diagnostics."""
    if not _test_ui_enabled():
        raise HTTPException(404, "Test UI is disabled in this environment")
    return {
        "status": "ok",
        "test_only": True,
        "test_only_note": TEST_ONLY_NOTE,
        "request_id": current_request_id(),
        **_index_status(),
    }


@app.get("/api/studies", dependencies=[Depends(verify_api_key)])
def list_studies() -> dict[str, object]:
    """All dataset studies that have at least one image on disk."""
    corpus = get_rag_corpus()
    return {
        "count": corpus.n_studies,
        "studies_total": corpus.studies_total,
        "studies_without_images": corpus.studies_without_images,
        "studies": [
            {
                "study_id": study_id,
                "n_images": len(corpus.studies[study_id].images),
                "labels": list(corpus.studies[study_id].labels),
                "views": [image.view for image in corpus.studies[study_id].images],
            }
            for study_id in study_ids_sorted(corpus)
        ],
    }


@app.get("/api/studies/{study_id}", dependencies=[Depends(verify_api_key)])
def get_study(study_id: str) -> dict[str, object]:
    """Query-study metadata: dataset labels, report text and images."""
    corpus = get_rag_corpus()
    study = corpus.studies.get(study_id.strip().upper())
    if study is None:
        raise HTTPException(404, f"study {study_id!r} has no images in the dataset")
    return {"mode": "study", "query": _public_study(study)}


@app.post(
    "/api/search/study",
    dependencies=[Depends(verify_api_key), Depends(enforce_query_rate_limit)],
)
def search_study(body: StudySearchRequest) -> dict[str, object]:
    """Retrieve similar studies for a dataset study, excluding itself."""
    corpus = get_rag_corpus()
    study_id = body.study_id.strip().upper()
    study = corpus.studies.get(study_id)
    if study is None:
        raise HTTPException(404, f"study {study_id!r} has no images in the dataset")

    paths = [image.path for image in study.images]
    try:
        results = search_mod.search(
            paths, k=body.k, exclude_study_id=study_id
        )
    except Exception as exc:  # noqa: BLE001 - surface the failure to the client
        logger.exception("study search failed for %s", study_id)
        raise HTTPException(500, f"search failed: {exc}") from exc
    if any(result["study_id"] == study_id for result in results):
        raise HTTPException(500, "self-exclusion failed: query study was returned")

    return {
        "mode": "study",
        "query": _public_study(study),
        "k": body.k,
        "results": [
            _result_card(result, corpus, [str(label) for label in study.labels])
            for result in results
        ],
    }


@app.post(
    "/api/search/images",
    dependencies=[Depends(verify_api_key), Depends(enforce_query_rate_limit)],
)
async def search_images(
    files: list[UploadFile] = File(..., description="1-2 chest X-ray images"),
    k: int = Form(10, ge=1, le=50),
) -> dict[str, object]:
    """Retrieve similar studies for uploaded images. No query labels are produced."""
    if not 1 <= len(files) <= MAX_UPLOADS:
        raise HTTPException(
            400, f"upload 1-{MAX_UPLOADS} images, received {len(files)}"
        )

    corpus = get_rag_corpus()
    directory = Path(tempfile.mkdtemp(prefix="medrag-query-"))
    try:
        paths = [
            await _save_upload(upload, directory, index)
            for index, upload in enumerate(files)
        ]
        results = await run_in_threadpool(
            partial(search_mod.search, paths, k=k)
        )
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - surface the failure to the client
        logger.exception("image upload search failed")
        raise HTTPException(500, f"search failed: {exc}") from exc
    finally:
        shutil.rmtree(directory, ignore_errors=True)

    return {
        "mode": "upload",
        "query": {
            "n_images": len(paths),
            "filenames": [upload.filename for upload in files],
            "labels": None,
            "note": "no labels or predictions are produced for uploaded images",
        },
        "k": k,
        "results": [_result_card(result, corpus) for result in results],
    }


def _validate_ask_inputs(
    question: str, study_id: str | None, files: list[UploadFile] | None
) -> tuple[str, str | None, list[UploadFile]]:
    """Shared validation for ``POST /api/ask`` and ``POST /api/ask/stream``."""
    question = question.strip()
    if not question:
        raise HTTPException(400, "question must not be empty")
    uploads = files or []
    if len(uploads) > RAG_MAX_UPLOADS:
        raise HTTPException(
            400, f"upload at most {RAG_MAX_UPLOADS} images, received {len(uploads)}"
        )
    study = study_id.strip().upper() if study_id and study_id.strip() else None
    if study is not None and study not in get_rag_corpus().studies:
        raise HTTPException(404, f"study {study!r} has no images in the dataset")
    return question, study, uploads


@app.post(
    "/api/ask",
    dependencies=[Depends(verify_api_key), Depends(enforce_query_rate_limit)],
)
async def ask_question(
    question: str = Form(..., min_length=1, description="Free-text question"),
    study_id: str | None = Form(None, description="Optional dataset study ID"),
    files: list[UploadFile] | None = File(None, description="Optional 1-2 images"),
) -> dict[str, object]:
    """Grounded QA over retrieved cases (image arm + text arm)."""
    question, study, uploads = _validate_ask_inputs(question, study_id, files)

    directory = Path(tempfile.mkdtemp(prefix="medrag-ask-"))
    try:
        paths = [
            await _save_upload(upload, directory, index)
            for index, upload in enumerate(uploads)
        ]
        result = await run_in_threadpool(
            partial(
                rag_ask,
                question,
                image_paths=paths or None,
                study_id=study,
                request_id=current_request_id(),
            )
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - surface the failure to the client
        logger.exception("RAG ask failed")
        raise HTTPException(500, f"ask failed: {exc}") from exc
    finally:
        shutil.rmtree(directory, ignore_errors=True)

    corpus = get_rag_corpus()
    result["sections"] = [
        _rag_public_section(section, corpus) for section in result.get("sections", [])
    ]
    result["request_id"] = current_request_id()
    return result


@app.get("/api/ask/confidence/{job_id}", dependencies=[Depends(verify_api_key)])
def ask_confidence(job_id: str) -> dict[str, object]:
    """Poll a background RAGAS confidence job started by ``POST /api/ask``."""
    job = get_confidence_job(job_id)
    if job is None:
        raise HTTPException(404, "unknown or expired confidence job")
    return job


@app.post(
    "/api/ask/stream",
    dependencies=[Depends(verify_api_key), Depends(enforce_query_rate_limit)],
)
async def ask_question_stream(
    response: Response,
    question: str = Form(..., min_length=1, description="Free-text question"),
    study_id: str | None = Form(None, description="Optional dataset study ID"),
    files: list[UploadFile] | None = File(None, description="Optional 1-2 images"),
) -> StreamingResponse:
    """``POST /api/ask`` streamed as Server-Sent Events.

    Events: ``sections`` (retrieval finished), ``start`` (provider chosen),
    ``token`` (newly verified text), ``final`` (the same payload as
    ``POST /api/ask``), or ``error``.  Concatenating the ``token`` payloads
    reproduces ``final``'s ``answer``; the product UI consumes this endpoint.
    """
    question, study, uploads = _validate_ask_inputs(question, study_id, files)
    corpus = get_rag_corpus()
    request_id = current_request_id()

    directory = Path(tempfile.mkdtemp(prefix="medrag-stream-"))
    try:
        paths = [
            await _save_upload(upload, directory, index)
            for index, upload in enumerate(uploads)
        ]
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise

    events = rag_ask_stream(
        question,
        image_paths=paths or None,
        study_id=study,
        request_id=request_id,
    )

    def sse():
        """Serialise pipeline events; remove the query images when done."""
        try:
            for event in events:
                if event["type"] == "sections":
                    event["sections"] = [
                        _rag_public_section(section, corpus)
                        for section in event.get("sections", [])
                    ]
                    event["request_id"] = request_id
                elif event["type"] == "final":
                    result = event["result"]
                    result["sections"] = [
                        _rag_public_section(section, corpus)
                        for section in result.get("sections", [])
                    ]
                    result["request_id"] = request_id
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as exc:  # noqa: BLE001 - report mid-stream failures
            logger.exception("RAG stream failed")
            payload = {"type": "error", "message": f"ask failed: {exc}"}
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        finally:
            shutil.rmtree(directory, ignore_errors=True)

    streaming = StreamingResponse(
        sse(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )
    # FastAPI discards headers set on the injected Response when a handler
    # returns its own Response subclass (StreamingResponse), so copy the
    # rate-limit headers set by enforce_query_rate_limit onto the stream.
    for header in ("X-RateLimit-Limit", "X-RateLimit-Remaining", "X-RateLimit-Reset"):
        if header in response.headers:
            streaming.headers[header] = response.headers[header]
    return streaming


@app.get("/api/images/{image_id}", dependencies=[Depends(verify_api_key)])
def get_image(image_id: str) -> FileResponse:
    """Serve one dataset image, restricted to files under data/."""
    path = _image_path_lookup().get(image_id)
    if path is None:
        raise HTTPException(404, f"unknown image {image_id!r}")
    resolved = path.resolve()
    if not resolved.is_file() or not resolved.is_relative_to(DATA_ROOT.resolve()):
        raise HTTPException(404, f"image {image_id!r} is not available")
    return FileResponse(
        resolved,
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=3600"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=7860, reload=False)
