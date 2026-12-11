"""TEST-ONLY FastAPI demo for the ``proj-v1`` retrieval index.

###############################################################################
#                                                                             #
#   TEST ONLY - NOT PRODUCTION CODE.                                          #
#                                                                             #
#   Retrieval endpoints live under ``/test/`` on purpose.  The grounded QA     #
#   endpoint is ``POST /api/ask``.  This module exists to exercise              #
#   ``src/search.py`` and ``src/rag/`` by hand.  It is not hardened, has no    #
#   auth, no rate limiting and no upload hygiene beyond a size/type check.     #
#   When testing is finished, delete ``app/main.py`` and                        #
#   ``app/static/index.html`` and nothing else in the project depends on them.  #
#                                                                             #
###############################################################################

Run
---
    $env:QDRANT_LOCAL_PATH = "data/qdrant_local"   # embedded store, as in load_qdrant.py
    .venv\\Scripts\\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 7860

Qdrant target resolution is exactly ``src.index.load_qdrant.resolve_targets``:
``QDRANT_LOCAL_PATH`` -> embedded store, otherwise ``QDRANT_URL``/
``QDRANT_API_KEY``, with optional ``QDRANT_CLOUD_URL``/``QDRANT_CLOUD_API_KEY``
and ``QDRANT_PRIORITY=cloud``.

Endpoints (all test-only)
-------------------------
    GET  /test/                     demo page (banner, two input modes, cards)
    GET  /test/health               target, index_version, counts
    GET  /test/studies              dropdown data for dataset studies
    GET  /test/studies/{study_id}   dataset labels, report and images
    POST /test/search/study         {"study_id": ..., "k": 10}
    POST /test/search/images        multipart ``files`` (1-2) + ``k``
    GET  /test/images/{image_id}    dataset image file
    POST /api/ask                   grounded QA (question, optional images/study_id)

The API never predicts labels for the query.  For a dataset study it shows the
study's *dataset* labels (IU X-Ray annotations) for comparison; for an upload it
shows nothing but the retrieved cases.
"""

from __future__ import annotations

import logging
import re
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from PIL import Image
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

import src.search as search_mod
from src.data.labeler import label_dataframe
from src.rag import config as rag_config
from src.rag.generate import llm_status
from src.rag.pipeline import ask as rag_ask
from src.rag.rerank import rerank_status

logger = logging.getLogger("thoraxrag.test_api")

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
TEST_PAGE_PATH = APP_DIR / "static" / "index.html"
DATA_ROOT = ROOT / "data"
STUDIES_PARQUET = DATA_ROOT / "processed" / "studies.parquet"
IMAGES_PARQUET = DATA_ROOT / "processed" / "images.parquet"
VIEWS_CSV = DATA_ROOT / "processed" / "image_views.csv"
FOLDS_CSV = DATA_ROOT / "processed" / "folds.csv"
PROJECTION_CSV = ROOT / "results" / "projection.csv"

TEST_ONLY_NOTE = (
    "TEST ONLY: every route is prefixed with /test/ and this app is a throwaway "
    "manual-testing harness. It has no auth, no rate limiting and no production "
    "hardening. Delete app/main.py and app/static/index.html when testing is over."
)

MAX_UPLOADS = 2
RAG_MAX_UPLOADS = 2
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
VIEW_ORDER = {"frontal": 0, "lateral": 1}


@dataclass(frozen=True)
class DemoCorpus:
    """Study metadata and image paths used by the demo page."""

    studies: dict[str, dict[str, object]]
    study_ids: list[str]
    path_by_image: dict[str, Path]
    n_studies_total: int
    n_studies_without_images: int


def _natural_key(study_id: str) -> tuple[int, str]:
    digits = re.sub(r"\D", "", study_id)
    return (int(digits) if digits else 0, study_id)


def _build_corpus() -> DemoCorpus:
    studies = pd.read_parquet(STUDIES_PARQUET)
    labeled = label_dataframe(studies)
    images = pd.read_parquet(IMAGES_PARQUET)
    views = pd.read_csv(VIEWS_CSV)
    folds = pd.read_csv(FOLDS_CSV)

    fold_by_study = dict(
        zip(folds["study_id"].astype(str), folds["fold"].astype(int), strict=False)
    )
    view_by_image = dict(
        zip(views["image_id"].astype(str), views["view"].astype(str), strict=False)
    )
    labels_by_study = {
        str(row.study_id): list(row.labels) for row in labeled.itertuples(index=False)
    }
    text_by_study = {
        str(row.study_id): (
            "" if pd.isna(row.findings) else str(row.findings),
            "" if pd.isna(row.impression) else str(row.impression),
        )
        for row in labeled.itertuples(index=False)
    }

    grouped: dict[str, list[dict[str, str]]] = {}
    path_by_image: dict[str, Path] = {}
    for row in images.itertuples(index=False):
        study_id = str(row.study_id)
        image_id = str(row.image_id)
        if not bool(row.file_exists) or study_id not in labels_by_study:
            continue
        path = Path(str(row.file_path))
        if not path.is_file():
            continue
        grouped.setdefault(study_id, []).append(
            {
                "image_id": image_id,
                "view": view_by_image.get(image_id, ""),
                "path": str(path),
            }
        )
        path_by_image[image_id] = path

    records: dict[str, dict[str, object]] = {}
    for study_id, study_images in grouped.items():
        study_images.sort(
            key=lambda image: (
                VIEW_ORDER.get(image["view"], 2),
                image["image_id"],
            )
        )
        findings, impression = text_by_study[study_id]
        records[study_id] = {
            "study_id": study_id,
            "fold": fold_by_study.get(study_id),
            "labels": labels_by_study[study_id],
            "findings": findings,
            "impression": impression,
            "images": study_images,
        }

    study_ids = sorted(records, key=_natural_key)
    return DemoCorpus(
        studies=records,
        study_ids=study_ids,
        path_by_image=path_by_image,
        n_studies_total=int(len(studies)),
        n_studies_without_images=int(len(studies)) - len(records),
    )


@lru_cache(maxsize=1)
def get_corpus() -> DemoCorpus:
    """Load study metadata once per process."""
    return _build_corpus()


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


def _public_images(study: dict[str, object]) -> list[dict[str, object]]:
    return [
        {
            "image_id": image["image_id"],
            "view": image["view"],
            "url": f"/test/images/{image['image_id']}",
        }
        for image in study["images"]  # type: ignore[union-attr]
    ]


def _public_study(study: dict[str, object]) -> dict[str, object]:
    """Study response without filesystem paths."""
    return {
        "study_id": study["study_id"],
        "fold": study["fold"],
        "labels": study["labels"],
        "findings": study["findings"],
        "impression": study["impression"],
        "images": _public_images(study),
    }


def _result_card(
    item: dict[str, object],
    corpus: DemoCorpus,
    query_labels: list[str] | None = None,
) -> dict[str, object]:
    study = corpus.studies.get(str(item["study_id"]), {})
    images = _public_images(study) if study else []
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


def _rag_public_section(section: dict, corpus: DemoCorpus) -> dict:
    """Add image URLs and drop filesystem paths from a RAG section."""
    cases = []
    for case in section["cases"]:
        study = corpus.studies.get(str(case["study_id"]), {})
        images = _public_images(study) if study else []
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
    started = time.perf_counter()
    corpus = get_corpus()
    logger.info(
        "Loaded %d indexed studies (%d total, %d without images)",
        len(corpus.study_ids),
        corpus.n_studies_total,
        corpus.n_studies_without_images,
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
    if count != len(corpus.study_ids):
        logger.warning(
            "collection/study mismatch: %s has %d points but the dropdown has "
            "%d studies",
            search_mod.COLLECTION_NAME,
            count,
            len(corpus.study_ids),
        )
    logger.info("Test API ready in %.1fs", time.perf_counter() - started)
    try:
        yield
    finally:
        search_mod.close_client()


app = FastAPI(
    title="ThoraxRAG test API",
    version="0.0.0-test",
    description=TEST_ONLY_NOTE,
    lifespan=lifespan,
)


@app.middleware("http")
async def test_only_headers(request, call_next):
    """Mark every response as test-only."""
    response = await call_next(request)
    response.headers["X-Test-Only"] = "true"
    response.headers["X-Test-Only-Note"] = (
        "Demo harness; remove app/main.py and app/static/index.html after testing"
    )
    if request.url.path.startswith("/test") and not request.url.path.startswith(
        "/test/images/"
    ):
        response.headers["Cache-Control"] = "no-store"
    return response


class StudySearchRequest(BaseModel):
    study_id: str = Field(..., min_length=1, description="IU X-Ray study ID")
    k: int = Field(10, ge=1, le=50)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/test/")


@app.get("/test", include_in_schema=False)
def test_page_redirect() -> RedirectResponse:
    return RedirectResponse("/test/")


@app.get("/test/", response_class=HTMLResponse, include_in_schema=False)
def test_page() -> HTMLResponse:
    if not TEST_PAGE_PATH.is_file():
        raise HTTPException(500, f"test page missing: {TEST_PAGE_PATH}")
    return HTMLResponse(TEST_PAGE_PATH.read_text(encoding="utf-8"))


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    """Silence the browser's favicon request; the page uses an inline icon."""
    return Response(status_code=204)


@app.get("/test/health")
def health() -> dict[str, object]:
    """Target, index version and counts shown in the page footer."""
    corpus = get_corpus()
    bundle = search_mod.load_projection()
    client = search_mod.get_client()
    collection = client.get_collection(search_mod.COLLECTION_NAME)
    metadata = collection.config.metadata or {}
    vectors = collection.config.params.vectors
    count = int(client.count(search_mod.COLLECTION_NAME, exact=True).count)
    distance = str(getattr(vectors, "distance", "")).split(".")[-1].lower()
    target = _target_description()
    return {
        "status": "ok",
        "test_only": True,
        "test_only_note": TEST_ONLY_NOTE,
        "qdrant_target": target,
        "qdrant_target_kind": (target or "").split(" ")[0] or None,
        "index_version": metadata.get("index_version") or bundle["index_version"],
        "bundle_index_version": bundle["index_version"],
        "collection": search_mod.COLLECTION_NAME,
        "dim": getattr(vectors, "size", None),
        "distance": distance,
        "points": count,
        "studies_in_dropdown": len(corpus.study_ids),
        "studies_total": corpus.n_studies_total,
        "studies_without_images": corpus.n_studies_without_images,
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
            "endpoint": "/api/ask",
        },
    }


@app.get("/test/studies")
def list_studies() -> dict[str, object]:
    """All dataset studies that have at least one image on disk."""
    corpus = get_corpus()
    return {
        "count": len(corpus.study_ids),
        "studies_total": corpus.n_studies_total,
        "studies_without_images": corpus.n_studies_without_images,
        "studies": [
            {
                "study_id": study_id,
                "n_images": len(corpus.studies[study_id]["images"]),
                "labels": corpus.studies[study_id]["labels"],
                "views": [
                    image["view"] for image in corpus.studies[study_id]["images"]
                ],
            }
            for study_id in corpus.study_ids
        ],
    }


@app.get("/test/studies/{study_id}")
def get_study(study_id: str) -> dict[str, object]:
    """Query-study metadata: dataset labels, report text and images."""
    corpus = get_corpus()
    study = corpus.studies.get(study_id.strip().upper())
    if study is None:
        raise HTTPException(404, f"study {study_id!r} has no images in the dataset")
    return {"mode": "study", "query": _public_study(study)}


@app.post("/test/search/study")
def search_study(body: StudySearchRequest) -> dict[str, object]:
    """Retrieve similar studies for a dataset study, excluding itself."""
    corpus = get_corpus()
    study_id = body.study_id.strip().upper()
    study = corpus.studies.get(study_id)
    if study is None:
        raise HTTPException(404, f"study {study_id!r} has no images in the dataset")

    paths = [Path(image["path"]) for image in study["images"]]
    try:
        results = search_mod.search(
            paths, k=body.k, exclude_study_id=study_id
        )
    except Exception as exc:  # noqa: BLE001 - surface the failure to the test UI
        logger.exception("study search failed for %s", study_id)
        raise HTTPException(500, f"search failed: {exc}") from exc
    if any(result["study_id"] == study_id for result in results):
        raise HTTPException(500, "self-exclusion failed: query study was returned")

    return {
        "mode": "study",
        "query": _public_study(study),
        "k": body.k,
        "results": [
            _result_card(result, corpus, [str(label) for label in study["labels"]])
            for result in results
        ],
    }


@app.post("/test/search/images")
async def search_images(
    files: list[UploadFile] = File(..., description="1-2 chest X-ray images"),
    k: int = Form(10, ge=1, le=50),
) -> dict[str, object]:
    """Retrieve similar studies for uploaded images. No query labels are produced."""
    if not 1 <= len(files) <= MAX_UPLOADS:
        raise HTTPException(
            400, f"upload 1-{MAX_UPLOADS} images, received {len(files)}"
        )

    corpus = get_corpus()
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
    except Exception as exc:  # noqa: BLE001 - surface the failure to the test UI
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


@app.post("/api/ask")
async def ask_question(
    question: str = Form(..., min_length=1, description="Free-text question"),
    study_id: str | None = Form(None, description="Optional dataset study ID"),
    files: list[UploadFile] | None = File(None, description="Optional 1-2 images"),
) -> dict[str, object]:
    """Grounded QA over retrieved cases (image arm + text arm)."""
    question = question.strip()
    if not question:
        raise HTTPException(400, "question must not be empty")
    uploads = files or []
    if len(uploads) > RAG_MAX_UPLOADS:
        raise HTTPException(
            400, f"upload at most {RAG_MAX_UPLOADS} images, received {len(uploads)}"
        )
    study = study_id.strip().upper() if study_id and study_id.strip() else None
    if study is not None and study not in get_corpus().studies:
        raise HTTPException(404, f"study {study!r} has no images in the dataset")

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
            )
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - surface the failure to the test UI
        logger.exception("RAG ask failed")
        raise HTTPException(500, f"ask failed: {exc}") from exc
    finally:
        shutil.rmtree(directory, ignore_errors=True)

    corpus = get_corpus()
    result["sections"] = [
        _rag_public_section(section, corpus) for section in result.get("sections", [])
    ]
    return result


@app.get("/test/images/{image_id}")
def get_image(image_id: str) -> FileResponse:
    """Serve one dataset image, restricted to files under data/."""
    corpus = get_corpus()
    path = corpus.path_by_image.get(image_id)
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
