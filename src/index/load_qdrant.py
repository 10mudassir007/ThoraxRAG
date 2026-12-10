"""Load image, indication, and report vectors into Qdrant collections.

Targets are chosen with environment variables:

- QDRANT_URL / QDRANT_API_KEY: local Qdrant HTTP endpoint (default
  http://localhost:6333).
- QDRANT_CLOUD_URL / QDRANT_CLOUD_API_KEY: Qdrant Cloud endpoint.
- QDRANT_PRIORITY=cloud tries cloud first, then local; otherwise local is tried
  first. If no URL is configured, QDRANT_LOCAL_PATH can point at an embedded
  qdrant-client directory.

Point IDs are deterministic UUIDv5 values derived from the collection name and
the image_id (images) or study_id (text), so re-running upserts the same points.
"""

from __future__ import annotations

import argparse
import json
import os
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient, models
from tqdm import tqdm

from src.data.labeler import label_dataframe
from src.embed.classify_views import load_image_embeddings
from src.embed.embed_images import MODEL_NAME

DEFAULT_IMAGES_DIR = Path("data/embeddings")
DEFAULT_IMAGES_PARQUET = Path("data/processed/images.parquet")
DEFAULT_VIEWS_CSV = Path("data/processed/image_views.csv")
DEFAULT_FOLDS_CSV = Path("data/processed/folds.csv")
DEFAULT_STUDIES_PARQUET = Path("data/processed/studies.parquet")
DEFAULT_TEXT_DIR = Path("data/embeddings/text")
DEFAULT_VIEW_CLASSIFIER_META = Path("models/view_classifier.json")
DEFAULT_BATCH_SIZE = 256
VECTOR_DIM = 512
IMAGE_COLLECTION = "images"
TEXT_COLLECTIONS = ("indication", "report")
IMAGE_EMBEDDING_VERSION = "images-v1"


@dataclass(frozen=True)
class Target:
    """One Qdrant connection target."""

    name: str
    url: str | None = None
    api_key: str | None = None
    path: Path | None = None

    def describe(self) -> str:
        if self.path is not None:
            return f"{self.name} (embedded, path={self.path})"
        key_state = "api key set" if self.api_key else "no api key"
        return f"{self.name} ({self.url}, {key_state})"


@dataclass(frozen=True)
class CollectionData:
    """Vectors, deterministic keys, payloads, and metadata for one collection."""

    name: str
    vectors: np.ndarray
    keys: Sequence[str]
    payloads: Sequence[dict[str, object]]
    index_version: str
    metadata: dict[str, object]


def resolve_targets() -> list[Target]:
    """Build the ordered target list from environment variables."""
    priority = os.getenv("QDRANT_PRIORITY", "local").strip().lower()
    local_path = os.getenv("QDRANT_LOCAL_PATH")
    if local_path:
        local = Target("local", path=Path(local_path))
    else:
        local = Target(
            "local",
            url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            api_key=os.getenv("QDRANT_API_KEY") or None,
        )

    cloud_url = os.getenv("QDRANT_CLOUD_URL")
    cloud = (
        Target("cloud", url=cloud_url, api_key=os.getenv("QDRANT_CLOUD_API_KEY") or None)
        if cloud_url
        else None
    )

    ordered = [cloud, local] if priority == "cloud" else [local, cloud]
    return [target for target in ordered if target is not None]


def connect(targets: Sequence[Target]) -> tuple[QdrantClient, Target]:
    """Return the first reachable client and its target, or raise with all errors."""
    errors: list[str] = []
    for target in targets:
        client: QdrantClient | None = None
        try:
            if target.path is not None:
                target.path.mkdir(parents=True, exist_ok=True)
                client = QdrantClient(path=str(target.path))
            else:
                client = QdrantClient(url=target.url, api_key=target.api_key, timeout=15)
            client.get_collections()
            return client, target
        except Exception as exc:  # noqa: BLE001 - report whichever target failed
            errors.append(f"{target.describe()}: {exc}")
            if client is not None:
                try:
                    client.close()
                except Exception:  # noqa: BLE001 - close must never mask the error
                    pass

    raise RuntimeError("could not connect to any Qdrant target:\n" + "\n".join(errors))


def point_id(collection: str, key: str) -> str:
    """Deterministic UUIDv5 point ID for an image or study key."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"medrag:{collection}:{key}"))


def view_classifier_version(meta_path: Path) -> tuple[str, dict[str, object]]:
    """Build a version stamp for the saved sklearn view classifier."""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    version = f"view-classifier-sklearn{meta['sklearn_version']}-n{meta['n_train']}"
    return version, meta


def load_fold_map(folds_csv: Path) -> dict[str, int]:
    """Map study_id -> fold."""
    folds = pd.read_csv(folds_csv)
    return dict(
        zip(folds["study_id"].astype(str), folds["fold"].astype(int), strict=False)
    )


def build_image_data(
    images_dir: Path,
    images_parquet: Path,
    views_csv: Path,
    folds_csv: Path,
    studies_parquet: Path,
    view_meta_path: Path,
) -> CollectionData:
    """Assemble the images collection from cached vectors and processed metadata."""
    vectors, image_ids = load_image_embeddings(images_dir)
    images = pd.read_parquet(images_parquet)
    views = pd.read_csv(views_csv)
    fold_by_study = load_fold_map(folds_csv)
    labeled = label_dataframe(pd.read_parquet(studies_parquet))

    study_by_image = dict(
        zip(images["image_id"].astype(str), images["study_id"].astype(str), strict=False)
    )
    view_by_image = dict(
        zip(views["image_id"].astype(str), views["view"].astype(str), strict=False)
    )
    labels_by_study = {
        str(study_id): list(labels)
        for study_id, labels in zip(
            labeled["study_id"].astype(str), labeled["labels"], strict=False
        )
    }

    payloads: list[dict[str, object]] = []
    missing: list[str] = []
    for image_id in image_ids:
        study_id = study_by_image.get(image_id)
        view = view_by_image.get(image_id)
        fold = fold_by_study.get(study_id, None) if study_id is not None else None
        if study_id is None or view is None or fold is None:
            missing.append(image_id)
            continue
        payloads.append(
            {
                "image_id": image_id,
                "study_id": study_id,
                "view": view,
                "fold": int(fold),
                "labels": labels_by_study.get(study_id, []),
            }
        )
    if missing:
        raise ValueError(f"{len(missing)} images lack study/view/fold metadata")

    classifier_version, classifier_meta = view_classifier_version(view_meta_path)
    index_version = f"{IMAGE_EMBEDDING_VERSION}+{classifier_version}"
    metadata = {
        "index_version": index_version,
        "image_embedding_version": IMAGE_EMBEDDING_VERSION,
        "view_classifier_version": classifier_version,
        "view_classifier_sklearn_version": classifier_meta.get("sklearn_version"),
        "embedding_model": MODEL_NAME,
        "dim": VECTOR_DIM,
        "distance": "cosine",
        "source_rows": len(image_ids),
        "loaded_at": datetime.now(timezone.utc).isoformat(),
    }
    return CollectionData(
        name=IMAGE_COLLECTION,
        vectors=vectors,
        keys=image_ids,
        payloads=payloads,
        index_version=index_version,
        metadata=metadata,
    )


def build_text_data(name: str, text_dir: Path, fold_by_study: dict[str, int]) -> CollectionData:
    """Assemble one text collection from its npy/index/metadata artifact."""
    artifact_dir = text_dir / name
    vectors = np.load(artifact_dir / "embeddings.npy")
    index = pd.read_parquet(artifact_dir / "index.parquet").sort_values("row")
    meta = json.loads((artifact_dir / "meta.json").read_text(encoding="utf-8"))

    study_ids = index["study_id"].astype(str).tolist()
    if vectors.shape[0] != len(study_ids):
        raise ValueError(f"{name}: {vectors.shape[0]} vectors but {len(study_ids)} index rows")
    if vectors.shape[1] != VECTOR_DIM:
        raise ValueError(f"{name}: expected dim {VECTOR_DIM}, got {vectors.shape[1]}")
    if index["row"].tolist() != list(range(len(study_ids))):
        raise ValueError(f"{name}: index rows are not contiguous from 0")

    missing = [study_id for study_id in study_ids if study_id not in fold_by_study]
    if missing:
        raise ValueError(f"{name}: {len(missing)} studies have no fold assignment")

    payloads = [
        {"study_id": study_id, "fold": int(fold_by_study[study_id])} for study_id in study_ids
    ]
    metadata = {
        "index_version": meta["index_version"],
        "artifact": name,
        "embedding_model": meta.get("model_id"),
        "context_length": meta.get("context_length"),
        "dim": int(meta.get("dim", vectors.shape[1])),
        "distance": "cosine",
        "source_rows": len(study_ids),
        "loaded_at": datetime.now(timezone.utc).isoformat(),
    }
    return CollectionData(
        name=name,
        vectors=np.asarray(vectors, dtype=np.float32),
        keys=study_ids,
        payloads=payloads,
        index_version=str(meta["index_version"]),
        metadata=metadata,
    )


def ensure_collection(client: QdrantClient, data: CollectionData) -> None:
    """Create the collection if needed, or verify its vector config and refresh metadata."""
    if client.collection_exists(data.name):
        info = client.get_collection(data.name)
        vectors = info.config.params.vectors
        if isinstance(vectors, dict) or vectors is None:
            raise RuntimeError(f"{data.name}: expected an unnamed vector, found {vectors}")
        if vectors.size != VECTOR_DIM or vectors.distance != models.Distance.COSINE:
            raise RuntimeError(
                f"{data.name}: vector config is {vectors.size}-d {vectors.distance}, "
                f"expected {VECTOR_DIM}-d cosine"
            )
        client.update_collection(data.name, metadata=data.metadata)
    else:
        client.create_collection(
            data.name,
            vectors_config=models.VectorParams(size=VECTOR_DIM, distance=models.Distance.COSINE),
            metadata=data.metadata,
        )


def upsert_points(
    client: QdrantClient,
    data: CollectionData,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> None:
    """Upsert all points in batches using deterministic IDs."""
    batches = range(0, len(data.keys), batch_size)
    for start in tqdm(batches, desc=f"{data.name} upsert", unit="batch"):
        stop = start + batch_size
        points = [
            models.PointStruct(
                id=point_id(data.name, key),
                vector=np.asarray(vector, dtype=np.float32).tolist(),
                payload=payload,
            )
            for key, vector, payload in zip(
                data.keys[start:stop],
                data.vectors[start:stop],
                data.payloads[start:stop],
                strict=False,
            )
        ]
        client.upsert(data.name, points=points, wait=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Load vectors into Qdrant collections.")
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--images-parquet", type=Path, default=DEFAULT_IMAGES_PARQUET)
    parser.add_argument("--views-csv", type=Path, default=DEFAULT_VIEWS_CSV)
    parser.add_argument("--folds-csv", type=Path, default=DEFAULT_FOLDS_CSV)
    parser.add_argument("--studies-parquet", type=Path, default=DEFAULT_STUDIES_PARQUET)
    parser.add_argument("--text-dir", type=Path, default=DEFAULT_TEXT_DIR)
    parser.add_argument(
        "--view-classifier-meta", type=Path, default=DEFAULT_VIEW_CLASSIFIER_META
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args()

    fold_by_study = load_fold_map(args.folds_csv)
    collections = [
        build_image_data(
            args.images_dir,
            args.images_parquet,
            args.views_csv,
            args.folds_csv,
            args.studies_parquet,
            args.view_classifier_meta,
        ),
        *(
            build_text_data(name, args.text_dir, fold_by_study)
            for name in TEXT_COLLECTIONS
        ),
    ]

    targets = resolve_targets()
    client, target = connect(targets)
    try:
        for data in collections:
            ensure_collection(client, data)
            upsert_points(client, data, batch_size=args.batch_size)

        expected = {data.name: len(data.keys) for data in collections}
        counts = {
            name: int(client.count(name, exact=True).count) for name in expected
        }
        stamps = {
            name: (client.get_collection(name).config.metadata or {}).get("index_version")
            for name in expected
        }
    finally:
        client.close()

    print(f"Qdrant target: {target.describe()}")
    print(f"QDRANT_PRIORITY: {os.getenv('QDRANT_PRIORITY', 'local')}")
    print()
    for data in collections:
        print(
            f"{data.name}: {counts[data.name]} points "
            f"(source {expected[data.name]}), index_version={stamps[data.name]}"
        )

    mismatches = [
        (name, counts[name], expected[name])
        for name in expected
        if counts[name] != expected[name]
    ]
    if mismatches:
        details = ", ".join(
            f"{name}: {count} != {expected_count}"
            for name, count, expected_count in mismatches
        )
        raise RuntimeError(f"Qdrant point count mismatch: {details}")


if __name__ == "__main__":
    main()
