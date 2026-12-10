"""The two retrieval arms used by the RAG layer.

Image arm (only with images or a study ID)
    ``proj-v1`` top 10.  For a dataset study the query vector is that study's
    stored cross-fit 17-d vector (the same vector indexed in Qdrant); uploads use
    the existing ``src.search.search`` path.  Study-mode searches exclude the
    study itself.

Text arm (always)
    The question is embedded with the BiomedCLIP text tower, centered with the
    saved report-v1 mean, and compared with the report collection.  The top 20
    are filtered to studies that have an image on disk and the top 8 are kept.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

import src.search as search_mod
from src.index.load_qdrant import point_id
from src.rag import config
from src.rag.centering import load_report_centering
from src.rag.corpus import RagCorpus, get_corpus

REPORT_COLLECTION = "report"


def _normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


@lru_cache(maxsize=1)
def load_text_encoder():
    """Load the BiomedCLIP text tower once per process."""
    from src.embed.embed_text import load_biomedclip_text_encoder

    encoder, _ = load_biomedclip_text_encoder(model_name=search_mod.EMBEDDING_MODEL)
    return encoder


@lru_cache(maxsize=1)
def _report_corpus() -> tuple[list[str], np.ndarray]:
    """Report vectors centered with the saved mean and L2-normalized.

    Prefer the Qdrant ``report`` collection; fall back to the report-v1
    embedding artifact when the embedded store is locked by another process.
    """
    mean = load_report_centering()
    ids, vectors = _load_report_from_qdrant()
    if ids is None:
        import pandas as pd

        vectors = np.load(config.REPORT_EMBEDDINGS)
        frame = pd.read_parquet(config.REPORT_INDEX).sort_values("row")
        ids = frame["study_id"].astype(str).tolist()
        if len(ids) != vectors.shape[0]:
            raise RuntimeError("report artifact ids and vectors disagree")
    centered = _normalize(np.asarray(vectors, dtype=np.float64) - mean[None, :])
    return ids, centered


def _load_report_from_qdrant() -> tuple[list[str] | None, np.ndarray | None]:
    """Scroll the report collection, or return (None, None) if unavailable."""
    try:
        client = search_mod.get_client()
        points = []
        offset = None
        while True:
            batch, offset = client.scroll(
                collection_name=REPORT_COLLECTION,
                limit=2048,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            points.extend(batch)
            if offset is None:
                break
        if not points:
            return None, None
        ids = [str(point.payload["study_id"]) for point in points]
        vectors = np.asarray([point.vector for point in points], dtype=np.float64)
        if vectors.shape[1] != 512:
            return None, None
        return ids, vectors
    except Exception:  # noqa: BLE001 - the artifact fallback is intentional
        return None, None


def _study_images(study_id: str, corpus: RagCorpus) -> list[dict[str, object]]:
    study = corpus.studies.get(study_id)
    if study is None:
        return []
    return [
        {"image_id": image.image_id, "view": image.view, "path": str(image.path)}
        for image in study.images
    ]


def _enrich(case: dict, corpus: RagCorpus) -> dict:
    """Attach corpus metadata and image references to one retrieved case."""
    study = corpus.studies.get(str(case["study_id"]))
    if study is None:
        case["labels"] = list(case.get("labels") or [])
        case["images"] = []
        return case
    case["labels"] = list(study.labels)
    case["findings"] = study.findings
    case["impression"] = study.impression
    case["fold"] = study.fold
    case["images"] = _study_images(study.study_id, corpus)
    return case


def image_search(
    *,
    study_id: str | None = None,
    image_paths: list[Path] | None = None,
    k: int = config.IMAGE_TOP_K,
) -> list[dict]:
    """Run the proj-v1 image arm for a study ID or uploaded image paths."""
    if not study_id and not image_paths:
        raise ValueError("image_search needs a study_id or image_paths")

    if study_id:
        study_id = study_id.strip().upper()
        client = search_mod.get_client()
        point = client.retrieve(
            collection_name=search_mod.COLLECTION_NAME,
            ids=[point_id(search_mod.COLLECTION_NAME, study_id)],
            with_vectors=True,
            with_payload=False,
        )
        if not point or point[0].vector is None:
            raise ValueError(f"study {study_id} has no indexed projection vector")
        from qdrant_client import models as qdrant_models

        response = client.query_points(
            collection_name=search_mod.COLLECTION_NAME,
            query=point[0].vector,
            query_filter=qdrant_models.Filter(
                must_not=[
                    qdrant_models.FieldCondition(
                        key="study_id",
                        match=qdrant_models.MatchValue(value=study_id),
                    )
                ]
            ),
            limit=k,
            with_payload=True,
            with_vectors=False,
        )
        raw = []
        for hit in response.points:
            payload = hit.payload or {}
            raw.append(
                {
                    "study_id": str(payload.get("study_id", "")),
                    "score": float(hit.score),
                    "labels": list(payload.get("labels", [])),
                    "fold": payload.get("fold"),
                    "findings": str(payload.get("findings", "")),
                    "impression": str(payload.get("impression", "")),
                }
            )
    else:
        raw = search_mod.search(image_paths, k=k)

    corpus = get_corpus()
    cases = []
    for item in raw:
        case = dict(item)
        case["section"] = "image"
        case = _enrich(case, corpus)
        if case["images"]:
            cases.append(case)
    return cases


@lru_cache(maxsize=128)
def _question_vector(question: str) -> np.ndarray:
    encoder = load_text_encoder()
    vector = np.asarray(encoder([question]), dtype=np.float64)[0]
    mean = load_report_centering()
    vector = vector - mean
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def text_search(
    question: str,
    *,
    top_candidates: int = config.TEXT_CANDIDATES,
    keep: int = config.TEXT_TOP_K,
) -> list[dict]:
    """Run the report-v1 text arm and keep image-backed studies."""
    question = question.strip()
    if not question:
        return []
    ids, centered = _report_corpus()
    scores = centered @ _question_vector(question)
    order = np.argsort(-scores, kind="stable")[:top_candidates]

    corpus = get_corpus()
    cases: list[dict] = []
    for index in order:
        study_id = ids[int(index)]
        if study_id not in corpus.studies:
            continue
        case = {
            "study_id": study_id,
            "score": float(scores[int(index)]),
            "section": "text",
        }
        case = _enrich(case, corpus)
        if not case["images"]:
            continue
        cases.append(case)
        if len(cases) >= keep:
            break
    return cases


def best_text_score(cases: list[dict]) -> float | None:
    """Best text-arm similarity, or None when the arm returned nothing."""
    scores = [float(case["score"]) for case in cases if case.get("section") == "text"]
    return max(scores) if scores else None