"""Study metadata used by the RAG layer.

Only studies with at least one readable image on disk are part of the
searchable corpus.  Labels come from the project labeler (the same labels used
by ``studies_proj``); findings and impression are the IU X-Ray report text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.data.labeler import label_dataframe
from src.rag import config

VIEW_ORDER = {"frontal": 0, "lateral": 1}


@dataclass(frozen=True)
class ImageRef:
    """One dataset image attached to a study."""

    image_id: str
    view: str
    path: Path


@dataclass(frozen=True)
class StudyMeta:
    """Everything the RAG layer may say about a retrieved study."""

    study_id: str
    fold: int | None
    labels: tuple[str, ...]
    findings: str
    impression: str
    images: tuple[ImageRef, ...]


@dataclass(frozen=True)
class RagCorpus:
    """Searchable study metadata and label base rates."""

    studies: dict[str, StudyMeta]
    label_names: tuple[str, ...]
    base_counts: dict[str, int]
    n_studies: int
    studies_total: int
    studies_without_images: int

    def base_rate(self, label: str) -> float:
        return self.base_counts.get(label, 0) / self.n_studies


def _natural_key(study_id: str) -> tuple[int, str]:
    digits = re.sub(r"\D", "", study_id)
    return (int(digits) if digits else 0, study_id)


def _build_corpus() -> RagCorpus:
    studies = pd.read_parquet(config.STUDIES_PARQUET)
    labeled = label_dataframe(studies)
    images = pd.read_parquet(config.IMAGES_PARQUET)
    views = pd.read_csv(config.VIEWS_CSV)
    folds = pd.read_csv(config.FOLDS_CSV)

    fold_by_study = dict(
        zip(folds["study_id"].astype(str), folds["fold"].astype(int), strict=False)
    )
    view_by_image = dict(
        zip(views["image_id"].astype(str), views["view"].astype(str), strict=False)
    )
    labels_by_study = {
        str(row.study_id): tuple(str(label) for label in row.labels)
        for row in labeled.itertuples(index=False)
    }
    text_by_study = {
        str(row.study_id): (
            "" if pd.isna(row.findings) else str(row.findings),
            "" if pd.isna(row.impression) else str(row.impression),
        )
        for row in labeled.itertuples(index=False)
    }

    grouped: dict[str, list[ImageRef]] = {}
    for row in images.itertuples(index=False):
        study_id = str(row.study_id)
        image_id = str(row.image_id)
        if not bool(row.file_exists) or study_id not in labels_by_study:
            continue
        path = Path(str(row.file_path))
        if not path.is_file():
            continue
        grouped.setdefault(study_id, []).append(
            ImageRef(
                image_id=image_id,
                view=view_by_image.get(image_id, ""),
                path=path,
            )
        )

    records: dict[str, StudyMeta] = {}
    for study_id, study_images in grouped.items():
        ordered = sorted(
            study_images,
            key=lambda image: (VIEW_ORDER.get(image.view, 2), image.image_id),
        )
        findings, impression = text_by_study[study_id]
        records[study_id] = StudyMeta(
            study_id=study_id,
            fold=fold_by_study.get(study_id),
            labels=labels_by_study[study_id],
            findings=findings,
            impression=impression,
            images=tuple(ordered),
        )

    label_names = sorted(
        {label for study in records.values() for label in study.labels}
    )
    base_counts = {label: 0 for label in label_names}
    for study in records.values():
        for label in study.labels:
            base_counts[label] += 1

    return RagCorpus(
        studies=records,
        label_names=tuple(label_names),
        base_counts=base_counts,
        n_studies=len(records),
        studies_total=int(len(studies)),
        studies_without_images=int(len(studies)) - len(records),
    )


@lru_cache(maxsize=1)
def get_corpus() -> RagCorpus:
    """Load the searchable corpus once per process."""
    return _build_corpus()


def study_ids_sorted(corpus: RagCorpus | None = None) -> list[str]:
    """Study IDs in natural order (CXR2 before CXR10)."""
    corpus = corpus or get_corpus()
    return sorted(corpus.studies, key=_natural_key)