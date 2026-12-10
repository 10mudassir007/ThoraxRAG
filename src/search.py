"""Search the final projection index.

The final system is:

    image -> BiomedCLIP (L2-normalized) -> study vector (mean of images)
          -> subtract the saved all-image centering mean -> L2-normalize
          -> per-label logistic-regression logits (17-d) -> L2-normalize
          -> cosine search in the ``studies_proj`` Qdrant collection.

The per-label models, the centering mean, the sklearn version and the
``index_version`` (``proj-v1``) live in ``models/studies_proj.joblib``.  The
Qdrant target is resolved with the same local/cloud environment-variable logic
as ``src/index/load_qdrant.py``.

Usage
-----
    from src.search import search
    results = search(["data/NLMCXR_png/CXR1_1_IM-0001-3001.png"], k=10)

    python -m src.search --image data/NLMCXR_png/CXR1_1_IM-0001-3001.png --k 5

Each result is a dict with ``study_id``, ``score``, ``labels``, ``fold``,
``findings``, ``impression`` and ``report`` (findings + impression).
"""

from __future__ import annotations

import argparse
import atexit
from pathlib import Path

import joblib
import numpy as np
from qdrant_client import models as qdrant_models

from src.eval.diagnostics import normalize_rows
from src.index.load_qdrant import connect, resolve_targets

INDEX_VERSION = "proj-v1"
COLLECTION_NAME = "studies_proj"
MODEL_PATH = Path("models/studies_proj.joblib")
META_PATH = Path("models/studies_proj.json")
VECTOR_DIM = 17
EMBEDDING_MODEL = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"

_bundle_cache: dict[str, dict[str, object]] = {}
_encoder = None
_client_state: tuple[object, object] | None = None


def load_projection(path: Path | str = MODEL_PATH) -> dict[str, object]:
    """Load and validate the saved projection bundle (cached per path)."""
    key = str(path)
    if key in _bundle_cache:
        return _bundle_cache[key]

    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"projection bundle not found: {model_path}; run "
            "`python -m src.index.build_final_index` first"
        )
    bundle = joblib.load(model_path)
    required = {
        "index_version",
        "sklearn_version",
        "label_names",
        "centering_mean",
        "models",
    }
    missing = required - set(bundle)
    if missing:
        raise RuntimeError(
            f"{model_path}: bundle is missing keys {sorted(missing)}"
        )
    if bundle["index_version"] != INDEX_VERSION:
        raise RuntimeError(
            f"{model_path}: index_version={bundle['index_version']!r}, "
            f"expected {INDEX_VERSION!r}"
        )
    mean = np.asarray(bundle["centering_mean"], dtype=np.float64)
    if mean.ndim != 1 or not np.all(np.isfinite(mean)):
        raise RuntimeError(f"{model_path}: invalid centering mean shape {mean.shape}")
    if len(bundle["models"]) != len(bundle["label_names"]):
        raise RuntimeError(
            f"{model_path}: {len(bundle['models'])} models for "
            f"{len(bundle['label_names'])} labels"
        )
    _bundle_cache[key] = bundle
    return bundle


def load_encoder():
    """Load the BiomedCLIP image encoder once per process."""
    global _encoder
    if _encoder is None:
        from src.embed.embed_images import load_biomedclip_encoder

        _encoder = load_biomedclip_encoder(model_name=EMBEDDING_MODEL, device="cpu")
    return _encoder


def get_client():
    """Connect once per process and close at exit."""
    global _client_state
    if _client_state is None:
        client, target = connect(resolve_targets())
        _client_state = (client, target)
        atexit.register(close_client)
    return _client_state[0]


def close_client() -> None:
    """Close the cached Qdrant client if one was opened."""
    global _client_state
    if _client_state is not None:
        client, _ = _client_state
        try:
            client.close()
        finally:
            _client_state = None


def _as_paths(image_paths) -> list[Path]:
    if isinstance(image_paths, (str, Path)):
        image_paths = [image_paths]
    paths = [Path(path) for path in image_paths]
    if not paths:
        raise ValueError("image_paths must contain at least one image")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"query image not found: {path}")
    return paths


def query_vector(image_paths) -> np.ndarray:
    """Embed images, center, project to 17-d logits and L2-normalize."""
    paths = _as_paths(image_paths)
    bundle = load_projection()
    encoder = load_encoder()

    image_vectors = np.asarray(encoder(paths), dtype=np.float64)
    if image_vectors.ndim != 2 or image_vectors.shape[1] != 512:
        raise RuntimeError(
            f"encoder returned shape {image_vectors.shape}; expected (n, 512)"
        )

    # Mean of the L2-normalized image embeddings, re-normalized: the study
    # vector used by the evaluation code before centering.
    study_vector = normalize_rows(image_vectors).mean(axis=0, keepdims=True)
    study_vector = normalize_rows(study_vector)
    centered = normalize_rows(study_vector - bundle["centering_mean"][None, :])

    logits = np.array(
        [model.decision_function(centered)[0] for model in bundle["models"]],
        dtype=np.float64,
    )
    vector = normalize_rows(logits[None, :])[0]
    if vector.shape != (VECTOR_DIM,):
        raise RuntimeError(f"projected vector shape {vector.shape}, expected ({VECTOR_DIM},)")
    return vector


def search(image_paths, k: int = 10, exclude_study_id: str | None = None) -> list[dict]:
    """Return the top-k studies for the given query image path(s).

    ``exclude_study_id`` removes that study from the candidate set, so a study
    can be searched against the rest of the corpus without retrieving itself.
    """
    if k <= 0:
        raise ValueError("k must be positive")

    vector = query_vector(image_paths)
    client = get_client()

    query_filter = None
    if exclude_study_id is not None:
        query_filter = qdrant_models.Filter(
            must_not=[
                qdrant_models.FieldCondition(
                    key="study_id",
                    match=qdrant_models.MatchValue(value=str(exclude_study_id)),
                )
            ]
        )

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector.tolist(),
        query_filter=query_filter,
        limit=k,
        with_payload=True,
        with_vectors=False,
    )

    results: list[dict] = []
    for point in response.points:
        payload = point.payload or {}
        findings = str(payload.get("findings", ""))
        impression = str(payload.get("impression", ""))
        results.append(
            {
                "study_id": str(payload.get("study_id", "")),
                "score": float(point.score),
                "labels": list(payload.get("labels", [])),
                "fold": payload.get("fold"),
                "findings": findings,
                "impression": impression,
                "report": f"FINDINGS: {findings}\nIMPRESSION: {impression}".strip(),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the final projection index.")
    parser.add_argument(
        "--image",
        action="append",
        required=True,
        help="query image path; repeat for a multi-image study",
    )
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--exclude", default=None, help="study_id to remove from results")
    args = parser.parse_args()

    results = search(args.image, k=args.k, exclude_study_id=args.exclude)
    print(
        f"Query images: {len(args.image)}; collection={COLLECTION_NAME}; "
        f"index_version={INDEX_VERSION}; exclude={args.exclude}"
    )
    for rank, result in enumerate(results, start=1):
        print(
            f"{rank:2d}. {result['study_id']:10s} score={result['score']:.4f} "
            f"labels={', '.join(result['labels']) or '(none)'}"
        )
        if result["findings"]:
            print(f"    FINDINGS: {result['findings'][:240]}")
        if result["impression"]:
            print(f"    IMPRESSION: {result['impression'][:160]}")


if __name__ == "__main__":
    main()
