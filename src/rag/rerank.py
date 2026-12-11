"""Cross-encoder reranking for both retrieval arms.

Cloud-first: Cohere Rerank is used when ``COHERE_API_KEY`` is set (easy to
deploy, no local model).  Otherwise a small sentence-transformers cross-encoder
runs on CPU.  ``RERANK_PROVIDER=off`` disables reranking.  If the reranker is
unavailable or errors, retrieval keeps its original order.
"""

from __future__ import annotations

import warnings
from functools import lru_cache

import numpy as np

from src.rag import config

COHERE_MAX_DOCUMENTS = 100


@lru_cache(maxsize=1)
def _cohere_client():
    import cohere

    return cohere.Client(api_key=config.COHERE_API_KEY)


@lru_cache(maxsize=1)
def _cross_encoder():
    from sentence_transformers import CrossEncoder

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CrossEncoder(config.RERANK_MODEL, device="cpu")


def rerank_provider() -> str | None:
    """Resolved provider: ``cohere``, ``local`` or None."""
    if config.RERANK_PROVIDER == "off":
        return None
    if config.RERANK_PROVIDER == "cohere":
        return "cohere" if config.COHERE_API_KEY else None
    if config.RERANK_PROVIDER == "local":
        return "local"
    return "cohere" if config.COHERE_API_KEY else "local"


def rerank(
    query: str, documents: list[str], top_k: int
) -> list[tuple[int, float]] | None:
    """Return ``(original_index, score)`` sorted by relevance, or None.

    ``None`` means reranking is disabled/unavailable; callers should keep the
    original order.
    """
    if not documents:
        return []
    query = (query or "").strip()
    if not query:
        return None
    provider = rerank_provider()
    if provider is None:
        return None
    try:
        if provider == "cohere":
            # Cohere Rerank accepts at most 100 documents per call, so a larger
            # candidate pool is scored in batches and merged by score.
            merged: list[tuple[int, float]] = []
            for start in range(0, len(documents), COHERE_MAX_DOCUMENTS):
                chunk = documents[start : start + COHERE_MAX_DOCUMENTS]
                response = _cohere_client().rerank(
                    model=config.COHERE_RERANK_MODEL,
                    query=query,
                    documents=[{"text": document} for document in chunk],
                    top_n=min(top_k, len(chunk)),
                )
                merged.extend(
                    (start + int(result.index), float(result.relevance_score))
                    for result in response.results
                )
            merged.sort(key=lambda item: -item[1])
            return merged[:top_k]

        model = _cross_encoder()
        scores = np.asarray(
            model.predict(
                [(query, document) for document in documents],
                batch_size=16,
                show_progress_bar=False,
            ),
            dtype=np.float64,
        )
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [(int(index), float(scores[index])) for index in order]
    except Exception:  # noqa: BLE001 - reranking is best-effort
        return None


def rerank_status() -> dict[str, object]:
    """Provider configuration for the health endpoint."""
    return {
        "provider": rerank_provider(),
        "mode": config.RERANK_PROVIDER,
        "candidates": config.RERANK_CANDIDATES,
        "local_model": config.RERANK_MODEL,
        "cohere_model": config.COHERE_RERANK_MODEL if config.COHERE_API_KEY else None,
    }