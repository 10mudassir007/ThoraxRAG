"""Build the final projection index (``proj-v1``).

Pipeline
--------
1. Load the cached BiomedCLIP image vectors (L2-normalized, 512-d).
2. Centering mean: mean of **all** image vectors (7,470 points); saved in the
   model bundle.
3. Study vector: normalized view mean of the unit image embeddings, then
   subtract the centering mean and L2-normalize (same study representation as
   the evaluation code).
4. Index vectors: per-label logistic-regression logits (C=1.0,
   class_weight="balanced", max_iter=2000) cross-fit over the existing 5
   study folds.  Every study's logits come from a model trained on the other
   four folds.  The 17-d logit vector is L2-normalized; cosine search then
   ranks studies by the angle between their logit vectors.
5. Query models: one logistic regression per label trained on all studies with
   image embeddings, saved to ``models/studies_proj.joblib`` together with the
   centering mean, the sklearn version and ``index_version="proj-v1"``.
6. Upsert into a new Qdrant collection ``studies_proj`` (17-d, cosine) using
   deterministic UUIDv5 IDs and the same local/cloud target resolution as
   ``src/index/load_qdrant.py``.  Payload: study_id, fold, labels, findings,
   impression.
7. Verify counts loudly and run one real image-path search for a random study.

Note
----
The corpus has 3,955 studies in ``folds.csv`` but only 3,851 studies have image
embeddings.  The 104 image-less studies cannot enter an image -> logits system,
so they are excluded and reported; any other count mismatch is fatal.

Existing artifacts are not modified: the script only writes the new
``models/studies_proj.*`` files and the new ``studies_proj`` collection.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from qdrant_client import models as qdrant_models
from sklearn import __version__ as SKLEARN_VERSION
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm

from src.data.labeler import label_dataframe
from src.eval.diagnostics import normalize_rows
from src.eval.run_baselines import CollectionVectors, label_matrix, study_image_vectors
from src.eval.run_fusion import load_image_rows
from src.index.load_qdrant import connect, point_id, resolve_targets
from src.search import (
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    INDEX_VERSION,
    META_PATH,
    MODEL_PATH,
    search,
)
from src.search import VECTOR_DIM as PROJECTION_DIM

DEFAULT_IMAGE_EMB_DIR = Path("data/embeddings")
DEFAULT_IMAGES_PARQUET = Path("data/processed/images.parquet")
DEFAULT_VIEWS_CSV = Path("data/processed/image_views.csv")
DEFAULT_FOLDS_CSV = Path("data/processed/folds.csv")
DEFAULT_STUDIES_PARQUET = Path("data/processed/studies.parquet")
DEFAULT_BATCH_SIZE = 256
PROBE_C = 1.0
PROBE_MAX_ITER = 2000
SEED = 42


def fit_one_logistic(
    features: np.ndarray, target: np.ndarray, seed: int
) -> tuple[LogisticRegression | None, float, int]:
    """Fit one balanced L2 logistic regression; return (model, constant, warnings)."""
    if len(np.unique(target)) < 2:
        return None, (20.0 if bool(target[0]) else -20.0), 0
    model = LogisticRegression(
        C=PROBE_C,
        class_weight="balanced",
        max_iter=PROBE_MAX_ITER,
        random_state=seed,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(features, target)
    non_converged = sum(
        1 for warning in caught if issubclass(warning.category, ConvergenceWarning)
    )
    return model, float("nan"), non_converged


def logits_for(
    model: LogisticRegression | None, constant: float, features: np.ndarray
) -> np.ndarray:
    """Decision-function logits, or the single-class fallback constant."""
    if model is None:
        return np.full(features.shape[0], constant, dtype=np.float64)
    return np.asarray(model.decision_function(features), dtype=np.float64)


def cross_fit_logits(
    features: np.ndarray,
    labels: np.ndarray,
    study_folds: np.ndarray,
    fold_values: list[int],
    seed: int,
) -> tuple[np.ndarray, int]:
    """Out-of-fold 17-d logits for every study, then L2-normalized."""
    n_studies, n_labels = labels.shape
    logits = np.zeros((n_studies, n_labels), dtype=np.float64)
    non_converged = 0
    for fold in fold_values:
        train = study_folds != fold
        test = study_folds == fold
        if not train.any() or not test.any():
            raise RuntimeError(f"fold {fold}: empty train or test split")
        for label_col in range(n_labels):
            model, constant, fold_warnings = fit_one_logistic(
                features[train], labels[train, label_col], seed
            )
            non_converged += fold_warnings
            logits[test, label_col] = logits_for(
                model, constant, features[test]
            )
    return normalize_rows(logits), non_converged


def fit_query_models(
    features: np.ndarray, labels: np.ndarray, seed: int
) -> tuple[list[LogisticRegression], int]:
    """One model per label trained on all studies; every label must be two-class."""
    models: list[LogisticRegression] = []
    non_converged = 0
    for label_col in range(labels.shape[1]):
        model, _, label_warnings = fit_one_logistic(
            features, labels[:, label_col], seed
        )
        if model is None:
            raise RuntimeError(
                f"label column {label_col} is single-class in the full training set"
            )
        non_converged += label_warnings
        models.append(model)
    return models, non_converged


def ensure_collection(client, metadata: dict[str, object]) -> None:
    """Create the 17-d cosine collection, or verify an existing one."""
    if client.collection_exists(COLLECTION_NAME):
        info = client.get_collection(COLLECTION_NAME)
        vectors = info.config.params.vectors
        if isinstance(vectors, dict) or vectors is None:
            raise RuntimeError(
                f"{COLLECTION_NAME}: expected an unnamed vector, found {vectors}"
            )
        if vectors.size != PROJECTION_DIM or vectors.distance != qdrant_models.Distance.COSINE:
            raise RuntimeError(
                f"{COLLECTION_NAME}: vector config is {vectors.size}-d "
                f"{vectors.distance}, expected {PROJECTION_DIM}-d cosine"
            )
        client.update_collection(COLLECTION_NAME, metadata=metadata)
    else:
        client.create_collection(
            COLLECTION_NAME,
            vectors_config=qdrant_models.VectorParams(
                size=PROJECTION_DIM, distance=qdrant_models.Distance.COSINE
            ),
            metadata=metadata,
        )


def upsert_points(
    client, study_ids: list[str], vectors: np.ndarray, payloads: list[dict], batch_size: int
) -> None:
    """Upsert deterministic IDs in batches."""
    batches = range(0, len(study_ids), batch_size)
    for start in tqdm(batches, desc=f"{COLLECTION_NAME} upsert", unit="batch"):
        stop = start + batch_size
        points = [
            qdrant_models.PointStruct(
                id=point_id(COLLECTION_NAME, study_id),
                vector=np.asarray(vector, dtype=np.float32).tolist(),
                payload=payload,
            )
            for study_id, vector, payload in zip(
                study_ids[start:stop],
                vectors[start:stop],
                payloads[start:stop],
                strict=False,
            )
        ]
        client.upsert(COLLECTION_NAME, points=points, wait=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the final proj-v1 index.")
    parser.add_argument("--image-emb-dir", type=Path, default=DEFAULT_IMAGE_EMB_DIR)
    parser.add_argument("--images-parquet", type=Path, default=DEFAULT_IMAGES_PARQUET)
    parser.add_argument("--views-csv", type=Path, default=DEFAULT_VIEWS_CSV)
    parser.add_argument("--folds-csv", type=Path, default=DEFAULT_FOLDS_CSV)
    parser.add_argument("--studies-parquet", type=Path, default=DEFAULT_STUDIES_PARQUET)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--example-k", type=int, default=5)
    parser.add_argument("--skip-example", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()

    (
        image_ids,
        image_study_ids_per_row,
        image_views,
        image_row_folds,
        image_vectors,
    ) = load_image_rows(args.image_emb_dir, args.views_csv, args.folds_csv)

    folds = pd.read_csv(args.folds_csv)
    fold_by_study = dict(
        zip(folds["study_id"].astype(str), folds["fold"].astype(int), strict=False)
    )

    studies = pd.read_parquet(args.studies_parquet)
    labeled = label_dataframe(studies)
    label_names = sorted({label for labels in labeled["labels"] for label in labels})
    matrix, study_index = label_matrix(labeled, label_names)

    collection = CollectionVectors(
        name="images",
        study_ids=image_study_ids_per_row,
        folds=image_row_folds,
        vectors=image_vectors,
        views=image_views,
    )
    study_ids, study_vectors = study_image_vectors(collection)
    study_ids = [str(study_id) for study_id in study_ids]
    study_folds = np.array([fold_by_study[study_id] for study_id in study_ids], dtype=np.int16)
    labels = matrix[[study_index[study_id] for study_id in study_ids]]
    fold_values = sorted({int(fold) for fold in fold_by_study.values()})

    studies_total = len(studies)
    studies_without_images = studies_total - len(study_ids)
    if studies_without_images < 0:
        raise RuntimeError(
            f"{len(study_ids)} image studies but only {studies_total} studies"
        )

    # Centering mean over every image point (all studies, all views).
    centering_mean = np.asarray(image_vectors, dtype=np.float64).mean(axis=0)
    if centering_mean.shape != (image_vectors.shape[1],):
        raise RuntimeError(f"centering mean shape {centering_mean.shape} is wrong")

    centered_study = normalize_rows(
        np.asarray(study_vectors, dtype=np.float64) - centering_mean
    )
    if centered_study.shape != (len(study_ids), 512):
        raise RuntimeError(f"centered study matrix shape {centered_study.shape} is wrong")

    index_vectors, cross_fit_warnings = cross_fit_logits(
        centered_study, labels, study_folds, fold_values, args.seed
    )
    query_models, query_warnings = fit_query_models(
        centered_study, labels, args.seed
    )

    index_norms = np.linalg.norm(index_vectors, axis=1)
    if not np.allclose(index_norms, 1.0, atol=1e-6):
        raise RuntimeError(
            f"index vectors are not unit-norm: min={index_norms.min():.6f} "
            f"max={index_norms.max():.6f}"
        )
    if index_vectors.shape != (len(study_ids), PROJECTION_DIM):
        raise RuntimeError(
            f"index matrix shape {index_vectors.shape} != "
            f"({len(study_ids)}, {PROJECTION_DIM})"
        )

    created_at = datetime.now(timezone.utc).isoformat()
    bundle = {
        "index_version": INDEX_VERSION,
        "sklearn_version": SKLEARN_VERSION,
        "label_names": label_names,
        "centering_mean": centering_mean,
        "models": query_models,
        "embedding_model": EMBEDDING_MODEL,
        "probe": {
            "type": "per-label logistic regression",
            "C": PROBE_C,
            "class_weight": "balanced",
            "max_iter": PROBE_MAX_ITER,
            "random_state": args.seed,
            "output": "decision_function logits",
            "normalize": "l2",
            "dim": PROJECTION_DIM,
        },
        "corpus": {
            "n_images": int(len(image_ids)),
            "n_studies_indexed": len(study_ids),
            "n_studies_total": studies_total,
            "n_studies_without_images": studies_without_images,
        },
        "created_at": created_at,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)

    meta = {
        "index_version": INDEX_VERSION,
        "system": "image -> centered BiomedCLIP study vector -> per-label logits",
        "collection": COLLECTION_NAME,
        "model_bundle": str(MODEL_PATH),
        "sklearn_version": SKLEARN_VERSION,
        "embedding_model": EMBEDDING_MODEL,
        "label_names": label_names,
        "dim": PROJECTION_DIM,
        "distance": "cosine",
        "probe": bundle["probe"],
        "centering_mean": {
            "location": "bundle:centering_mean",
            "dim": int(centering_mean.shape[0]),
            "norm": float(np.linalg.norm(centering_mean)),
            "source": "mean of all image embeddings",
        },
        "corpus": bundle["corpus"],
        "cross_fit": "each study's logits come from a model trained on the other four folds",
        "created_at": created_at,
    }
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    metadata = {
        "index_version": INDEX_VERSION,
        "system": "projection",
        "embedding_model": EMBEDDING_MODEL,
        "sklearn_version": SKLEARN_VERSION,
        "probe": "per-label logistic regression (C=1.0, class_weight=balanced)",
        "dim": PROJECTION_DIM,
        "distance": "cosine",
        "source_studies": len(study_ids),
        "source_studies_total": studies_total,
        "studies_without_images": studies_without_images,
        "loaded_at": created_at,
    }

    images = pd.read_parquet(args.images_parquet)
    paths_by_study: dict[str, list[str]] = {}
    for study_id, file_path in zip(
        images["study_id"].astype(str), images["file_path"].astype(str), strict=False
    ):
        paths_by_study.setdefault(study_id, []).append(file_path)

    text_by_study = {
        str(row.study_id): (
            "" if pd.isna(row.findings) else str(row.findings),
            "" if pd.isna(row.impression) else str(row.impression),
        )
        for row in studies.itertuples(index=False)
    }
    payloads = []
    for row, study_id in enumerate(study_ids):
        findings, impression = text_by_study[study_id]
        payloads.append(
            {
                "study_id": study_id,
                "fold": int(study_folds[row]),
                "labels": [label_names[col] for col in np.flatnonzero(labels[row])],
                "findings": findings,
                "impression": impression,
            }
        )

    targets = resolve_targets()
    client, target = connect(targets)
    try:
        ensure_collection(client, metadata)
        upsert_points(
            client, study_ids, index_vectors, payloads, args.batch_size
        )

        count = int(client.count(COLLECTION_NAME, exact=True).count)
        stored = client.retrieve(
            COLLECTION_NAME, ids=[point_id(COLLECTION_NAME, study_ids[0])], with_payload=True
        )
        if not stored:
            raise RuntimeError(f"{COLLECTION_NAME}: first point was not retrievable")
        stored_payload = stored[0].payload or {}
        required_payload = {"study_id", "fold", "labels", "findings", "impression"}
        missing_payload = required_payload - set(stored_payload)
        if missing_payload:
            raise RuntimeError(
                f"{COLLECTION_NAME}: payload missing {sorted(missing_payload)}"
            )
        stored_meta = client.get_collection(COLLECTION_NAME).config.metadata or {}
    finally:
        client.close()

    if count != len(study_ids):
        raise RuntimeError(
            f"{COLLECTION_NAME}: Qdrant count {count} != expected {len(study_ids)}"
        )
    stored_version = stored_meta.get("index_version")
    if stored_version != INDEX_VERSION:
        raise RuntimeError(
            f"{COLLECTION_NAME}: metadata index_version={stored_version!r}, "
            f"expected {INDEX_VERSION!r}"
        )
    if len(study_ids) != len(set(study_ids)):
        raise RuntimeError("duplicate study_ids in the index")

    print(
        f"Images: {len(image_ids)} points, {len(study_ids)} studies with embeddings "
        f"({studies_total} studies total; {studies_without_images} without images, excluded)"
    )
    print(
        f"Centering mean: dim={centering_mean.shape[0]}, "
        f"norm={np.linalg.norm(centering_mean):.6f} (all images)"
    )
    print(
        f"Index vectors: {index_vectors.shape[0]} x {index_vectors.shape[1]}, "
        f"L2-normalized; cross-fit over folds {fold_values}"
    )
    print(
        f"Models: {len(query_models)} logistic regressions trained on all "
        f"{len(study_ids)} indexed studies (C={PROBE_C}, class_weight=balanced, "
        f"max_iter={PROBE_MAX_ITER}); sklearn {SKLEARN_VERSION}; "
        f"index_version={INDEX_VERSION}"
    )
    print(
        f"Convergence warnings: cross-fit={cross_fit_warnings}, "
        f"query-model={query_warnings}"
    )
    print(f"Saved model bundle: {MODEL_PATH}")
    print(f"Saved metadata: {META_PATH}")
    print(f"Qdrant target: {target.describe()}")
    print(
        f"{COLLECTION_NAME}: {count} points (expected {len(study_ids)}), "
        f"index_version={stored_meta.get('index_version')}"
    )
    print(f"Total build time: {time.perf_counter() - started:.1f}s")
    print()

    if args.skip_example:
        return

    example_rng = np.random.default_rng(args.seed)
    example_study = study_ids[int(example_rng.integers(0, len(study_ids)))]
    example_paths = paths_by_study.get(example_study, [])
    if not example_paths:
        raise RuntimeError(f"example study {example_study} has no image paths")
    if example_study not in study_index:
        raise RuntimeError(f"example study {example_study} is missing from studies.parquet")

    print(
        f"Example search: study {example_study} "
        f"({len(example_paths)} query image(s), k={args.example_k}, self excluded)"
    )
    results = search(
        example_paths, k=args.example_k, exclude_study_id=example_study
    )
    if any(result["study_id"] == example_study for result in results):
        raise RuntimeError("self-exclusion failed: query study was returned")
    for rank, result in enumerate(results, start=1):
        print(
            f"  {rank:2d}. {result['study_id']:10s} score={result['score']:.4f} "
            f"labels={', '.join(result['labels']) or '(none)'}"
        )
        if result["impression"]:
            print(f"      IMPRESSION: {result['impression'][:160]}")
    print(
        f"Done in {time.perf_counter() - started:.1f}s"
    )


if __name__ == "__main__":
    main()
