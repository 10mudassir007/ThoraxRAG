"""Leave-fold-out retrieval baselines over the local Qdrant store.

Protocol
--------
- Queries in fold k search only points whose study fold is not k, so a query
  study can never retrieve itself.
- Image retrieval returns image points; hits are aggregated to studies by taking
  the maximum score per study. A study's query vector is the L2-normalized mean
  of its per-view mean embeddings (frontal and/or lateral).
- Text retrieval uses the indication vector as the query against the report
  collection, and is restricted to studies with a usable indication.
- Relevance is study-level: a retrieved study is relevant for label L when it is
  positive for L. A query only counts for L when the query study is positive for
  L and at least one candidate study is positive for L; those queries are
  counted in ``n_queries``.
- Metrics: precision@10, recall@10 (at least one relevant study in the top 10),
  and average precision. Macro averages are unweighted means of the per-label
  values over all 17 labels and over the 8 rarest labels by prevalence.
- 95% percentile bootstrap CIs (1,000 resamples by default) resample query
  studies; macro CIs resample the query pool and recompute the macro average.

The local store is read only: vectors, study ids, and folds are pulled from the
Qdrant collections, then exact cosine search is done in numpy per fold. That is
equivalent to a brute-force Qdrant search (the collection is small) but orders
of magnitude faster than one round trip per query.
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient

from src.data.labeler import label_dataframe

DEFAULT_FOLDS_CSV = Path("data/processed/folds.csv")
DEFAULT_STUDIES_PARQUET = Path("data/processed/studies.parquet")
DEFAULT_RESULTS_CSV = Path("results/baselines.csv")
DEFAULT_LOCAL_PATH = Path("data/qdrant_local")
DEFAULT_TEXT_DIR = Path("data/embeddings/text")
VECTOR_DIM = 512
TOP_K = 10
N_BOOTSTRAP = 1000
SEED = 42
METRICS = ("precision@10", "recall@10", "map")


@dataclass
class CollectionVectors:
    """Vectors and per-point metadata pulled from one Qdrant collection."""

    name: str
    study_ids: np.ndarray
    folds: np.ndarray
    vectors: np.ndarray
    views: np.ndarray | None = None


@dataclass
class RunResult:
    """Per-query, per-label metrics for one method/subset combination."""

    method: str
    subset: str
    query_ids: list[str]
    p10: np.ndarray
    hit10: np.ndarray
    ap: np.ndarray
    valid: np.ndarray
    relevant: np.ndarray
    candidates: np.ndarray
    label_names: list[str] = field(default_factory=list)

    @property
    def n_queries(self) -> int:
        return len(self.query_ids)


def load_points(client: QdrantClient, name: str) -> CollectionVectors:
    """Scroll an entire collection and return vectors with study ids and folds."""
    points = []
    offset = None
    while True:
        batch, offset = client.scroll(
            collection_name=name,
            limit=2048,
            offset=offset,
            with_payload=True,
            with_vectors=True,
        )
        points.extend(batch)
        if offset is None:
            break
    if not points:
        raise RuntimeError(f"collection {name!r} is empty")

    study_ids = np.array([str(point.payload["study_id"]) for point in points])
    folds = np.array([int(point.payload["fold"]) for point in points], dtype=np.int16)
    views = np.array([str(point.payload.get("view", "")) for point in points], dtype=object)
    vectors = np.asarray([point.vector for point in points], dtype=np.float32)
    if vectors.shape[1] != VECTOR_DIM:
        raise RuntimeError(f"{name}: expected {VECTOR_DIM}-d vectors, got {vectors.shape[1]}")
    return CollectionVectors(
        name=name, study_ids=study_ids, folds=folds, vectors=vectors, views=views
    )


def study_image_vectors(images: CollectionVectors) -> tuple[list[str], np.ndarray]:
    """Mean of per-view image embeddings per study, then L2-normalize."""
    norms = np.linalg.norm(images.vectors, axis=1, keepdims=True)
    if not np.allclose(norms, 1.0, atol=1e-4):
        raise RuntimeError("image embeddings are not L2-normalized; refusing to average them")
    if images.views is None or (images.views == "").any():
        raise RuntimeError("image payloads are missing the view field")
    unit = images.vectors / np.maximum(norms, 1e-12)

    studies, study_codes = np.unique(images.study_ids, return_inverse=True)
    # Fold is study-level; verify the payload is consistent before collapsing.
    fold_by_study: dict[str, int] = {}
    for study_id, fold in zip(images.study_ids, images.folds, strict=False):
        if fold_by_study.setdefault(study_id, int(fold)) != int(fold):
            raise RuntimeError(f"{study_id}: inconsistent folds across its images")

    # Average each view separately, then average the views that exist, so a
    # study with duplicate images of one view is not weighted twice.
    bucket = (images.views == "lateral").astype(np.int8)
    n_studies = len(studies)
    accum = np.zeros((n_studies * 2, unit.shape[1]), dtype=np.float64)
    np.add.at(accum, study_codes * 2 + bucket, unit)
    counts = np.bincount(study_codes * 2 + bucket, minlength=n_studies * 2)

    view_means = accum.reshape(n_studies, 2, -1)
    present = (counts.reshape(n_studies, 2) > 0).astype(np.float64)
    averaged = (view_means * present[:, :, None]).sum(axis=1) / np.maximum(
        present.sum(axis=1, keepdims=True), 1.0
    )
    averaged /= np.maximum(np.linalg.norm(averaged, axis=1, keepdims=True), 1e-12)
    return studies.tolist(), averaged.astype(np.float32)


def label_matrix(
    labeled: pd.DataFrame, label_names: list[str]
) -> tuple[np.ndarray, dict[str, int]]:
    """Boolean (n_studies, n_labels) matrix and study_id -> row index."""
    index = {str(study_id): row for row, study_id in enumerate(labeled["study_id"])}
    matrix = np.zeros((len(labeled), len(label_names)), dtype=bool)
    position = {label: col for col, label in enumerate(label_names)}
    for row, labels in enumerate(labeled["labels"]):
        for label in labels:
            matrix[row, position[label]] = True
    return matrix, index


def evaluate_run(
    method: str,
    subset: str,
    query_ids: list[str],
    query_vectors: np.ndarray,
    query_folds: np.ndarray,
    corpus_study_ids: np.ndarray,
    corpus_folds: np.ndarray,
    corpus_vectors: np.ndarray,
    matrix: np.ndarray,
    study_index: dict[str, int],
    label_names: list[str],
    fold_values: list[int],
    top_k: int = TOP_K,
) -> RunResult:
    """Rank each query within its fold and compute per-label metrics."""
    n_queries = len(query_ids)
    n_labels = len(label_names)
    p10 = np.zeros((n_queries, n_labels), dtype=np.float64)
    hit10 = np.zeros((n_queries, n_labels), dtype=np.float64)
    ap = np.full((n_queries, n_labels), np.nan, dtype=np.float64)
    valid = np.zeros((n_queries, n_labels), dtype=bool)
    relevant = np.zeros((n_queries, n_labels), dtype=np.int32)
    candidates = np.zeros((n_queries, n_labels), dtype=np.int32)
    query_labels = matrix[[study_index[str(study_id)] for study_id in query_ids]]

    for fold in sorted({int(value) for value in fold_values}):
        query_rows = np.flatnonzero(query_folds == fold)
        if query_rows.size == 0:
            continue
        corpus_rows = np.flatnonzero(corpus_folds != fold)
        if corpus_rows.size == 0:
            raise RuntimeError(f"fold {fold}: no candidate points")

        study_codes, study_ids = pd.factorize(corpus_study_ids[corpus_rows])
        n_studies = len(study_ids)

        # Group corpus rows by study (stable sort keeps ties deterministic),
        # then reduce to the max image score per study.
        column_order = np.argsort(study_codes, kind="stable")
        sorted_codes = study_codes[column_order]
        starts = np.flatnonzero(np.r_[True, sorted_codes[1:] != sorted_codes[:-1]])
        scores = query_vectors[query_rows] @ corpus_vectors[corpus_rows].T
        study_scores = np.maximum.reduceat(scores[:, column_order], starts, axis=1)

        ranking = np.argsort(-study_scores, axis=1, kind="stable")
        corpus_matrix = matrix[[study_index[str(study_id)] for study_id in study_ids]]

        rank_positions = np.arange(1, n_studies + 1, dtype=np.float64)
        for label_col in range(n_labels):
            rel = corpus_matrix[ranking, label_col]
            relevant_count = rel.sum(axis=1)
            p10[query_rows, label_col] = rel[:, :top_k].sum(axis=1) / top_k
            hit10[query_rows, label_col] = rel[:, :top_k].any(axis=1)
            relevant[query_rows, label_col] = relevant_count
            candidates[query_rows, label_col] = n_studies
            valid[query_rows, label_col] = (
                query_labels[query_rows, label_col] & (relevant_count > 0)
            )

            has_relevant = relevant_count > 0
            if has_relevant.any():
                precision_at_rank = np.cumsum(rel, axis=1) / rank_positions
                average_precision = (precision_at_rank * rel).sum(axis=1) / np.maximum(
                    relevant_count, 1
                )
                ap[query_rows, label_col] = np.where(
                    has_relevant, average_precision, np.nan
                )

    return RunResult(
        method=method,
        subset=subset,
        query_ids=query_ids,
        p10=p10,
        hit10=hit10,
        ap=ap,
        valid=valid,
        relevant=relevant,
        candidates=candidates,
        label_names=label_names,
    )


def per_label_values(run: RunResult, label_index: int, metric: str) -> np.ndarray:
    """Metric values over the queries that count for this label."""
    mask = run.valid[:, label_index]
    values = {"precision@10": run.p10, "recall@10": run.hit10, "map": run.ap}[metric]
    return values[mask, label_index]


def bootstrap_mean_ci(
    values: np.ndarray, rng: np.random.Generator, n_bootstrap: int
) -> tuple[float, float]:
    """95% percentile CI for the mean, resampling query studies."""
    if values.size == 0:
        return float("nan"), float("nan")
    if values.size == 1:
        return float(values[0]), float(values[0])
    draws = rng.integers(0, values.size, size=(n_bootstrap, values.size))
    means = values[draws].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def macro_bootstrap_cis(
    run: RunResult,
    label_indices: list[int],
    rng: np.random.Generator,
    n_bootstrap: int,
) -> dict[str, tuple[float, float]]:
    """Bootstrap the macro average by resampling the shared query pool."""
    pool = run.n_queries
    masks = {label: run.valid[:, label] for label in label_indices}
    metrics = {"precision@10": run.p10, "recall@10": run.hit10, "map": run.ap}
    draws: dict[str, list[float]] = {metric: [] for metric in metrics}

    for _ in range(n_bootstrap):
        sampled = rng.integers(0, pool, size=pool)
        counts = np.bincount(sampled, minlength=pool).astype(np.float64)
        for metric, values in metrics.items():
            per_label = []
            for label in label_indices:
                mask = masks[label]
                weight = counts[mask]
                total = weight.sum()
                if total == 0:
                    continue
                per_label.append(float((weight * values[mask, label]).sum() / total))
            draws[metric].append(float(np.mean(per_label)) if per_label else float("nan"))

    return {
        metric: tuple(float(v) for v in np.nanpercentile(draws[metric], [2.5, 97.5]))
        for metric in metrics
    }


def random_precision(run: RunResult, label_index: int) -> float:
    """Expected precision@10 when ranking candidates uniformly at random."""
    mask = run.valid[:, label_index]
    if not mask.any():
        return float("nan")
    return float((run.relevant[mask, label_index] / run.candidates[mask, label_index]).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description="Leave-fold-out retrieval baselines.")
    parser.add_argument("--qdrant-path", type=Path, default=None)
    parser.add_argument("--folds-csv", type=Path, default=DEFAULT_FOLDS_CSV)
    parser.add_argument("--studies-parquet", type=Path, default=DEFAULT_STUDIES_PARQUET)
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_RESULTS_CSV)
    parser.add_argument("--text-dir", type=Path, default=DEFAULT_TEXT_DIR)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    local_path = args.qdrant_path or Path(
        os.getenv("QDRANT_LOCAL_PATH") or DEFAULT_LOCAL_PATH
    )
    if not local_path.exists():
        raise SystemExit(
            f"local Qdrant store not found at {local_path}; run src/index/load_qdrant.py first"
        )

    started = time.perf_counter()
    client = QdrantClient(path=str(local_path))
    try:
        images = load_points(client, "images")
        reports = load_points(client, "report")
        indications = load_points(client, "indication")
    finally:
        client.close()

    folds = pd.read_csv(args.folds_csv)
    fold_by_study = dict(
        zip(folds["study_id"].astype(str), folds["fold"].astype(int), strict=False)
    )
    for collection in (images, reports, indications):
        payload_folds = dict(
            zip(collection.study_ids.tolist(), collection.folds.tolist(), strict=False)
        )
        mismatched = [
            study_id
            for study_id, fold in payload_folds.items()
            if study_id not in fold_by_study or fold_by_study[study_id] != fold
        ]
        if mismatched:
            raise RuntimeError(
                f"{collection.name}: {len(mismatched)} payload folds disagree with folds.csv"
            )

    studies = pd.read_parquet(args.studies_parquet)
    labeled = label_dataframe(studies)
    label_names = sorted({label for labels in labeled["labels"] for label in labels})
    matrix, study_index = label_matrix(labeled, label_names)
    fold_values = sorted({int(fold) for fold in fold_by_study.values()})

    has_indication = pd.read_parquet(
        args.text_dir / "indication" / "has_indication.parquet"
    )
    indicated_studies = set(
        has_indication.loc[has_indication["has_indication"], "study_id"].astype(str)
    )

    image_study_ids, image_study_vectors = study_image_vectors(images)
    image_study_position = {
        study_id: row for row, study_id in enumerate(image_study_ids)
    }
    image_query_fold = np.array(
        [fold_by_study[study_id] for study_id in image_study_ids], dtype=np.int16
    )
    image_subset_ids = [s for s in image_study_ids if s in indicated_studies]
    image_subset_rows = np.array(
        [image_study_position[s] for s in image_subset_ids], dtype=np.int64
    )
    image_subset_fold = image_query_fold[image_subset_rows]

    indication_position = {
        study_id: row for row, study_id in enumerate(indications.study_ids.tolist())
    }
    text_query_ids = sorted(indicated_studies)
    text_query_rows = np.array(
        [indication_position[study_id] for study_id in text_query_ids], dtype=np.int64
    )
    text_query_vectors = indications.vectors[text_query_rows]
    text_query_fold = indications.folds[text_query_rows]

    prevalence = matrix.sum(axis=0)
    rarest = np.argsort(prevalence, kind="stable")[:8]
    rarest_names = [label_names[i] for i in rarest]

    runs = [
        evaluate_run(
            "image",
            "all",
            image_study_ids,
            image_study_vectors,
            image_query_fold,
            images.study_ids,
            images.folds,
            images.vectors,
            matrix,
            study_index,
            label_names,
            fold_values,
            top_k=args.top_k,
        ),
        evaluate_run(
            "image",
            "has_indication",
            image_subset_ids,
            image_study_vectors[image_subset_rows],
            image_subset_fold,
            images.study_ids,
            images.folds,
            images.vectors,
            matrix,
            study_index,
            label_names,
            fold_values,
            top_k=args.top_k,
        ),
        evaluate_run(
            "text",
            "has_indication",
            text_query_ids,
            text_query_vectors,
            text_query_fold,
            reports.study_ids,
            reports.folds,
            reports.vectors,
            matrix,
            study_index,
            label_names,
            fold_values,
            top_k=args.top_k,
        ),
    ]

    rng = np.random.default_rng(args.seed)
    rows: list[dict[str, object]] = []
    for run in runs:
        for label_index, label in enumerate(label_names):
            for metric in METRICS:
                values = per_label_values(run, label_index, metric)
                low, high = bootstrap_mean_ci(values, rng, args.n_bootstrap)
                rows.append(
                    {
                        "label": label,
                        "method": run.method,
                        "subset": run.subset,
                        "n_queries": int(values.size),
                        "metric": metric,
                        "value": float(np.nanmean(values)) if values.size else float("nan"),
                        "ci_low": low,
                        "ci_high": high,
                    }
                )

        for group_name, label_indices in (
            ("macro_all_17", list(range(len(label_names)))),
            ("macro_rarest8", rarest.tolist()),
        ):
            cis = macro_bootstrap_cis(run, label_indices, rng, args.n_bootstrap)
            for metric in METRICS:
                per_label_means = [
                    float(np.nanmean(per_label_values(run, label_index, metric)))
                    for label_index in label_indices
                ]
                rows.append(
                    {
                        "label": group_name,
                        "method": run.method,
                        "subset": run.subset,
                        "n_queries": run.n_queries,
                        "metric": metric,
                        "value": float(np.nanmean(per_label_means)),
                        "ci_low": cis[metric][0],
                        "ci_high": cis[metric][1],
                    }
                )

    results = pd.DataFrame(rows)
    results["value"] = results["value"].round(6)
    results["ci_low"] = results["ci_low"].round(6)
    results["ci_high"] = results["ci_high"].round(6)
    args.results_csv.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.results_csv, index=False)

    print("Qdrant store:", local_path.resolve())
    print(
        f"Points: images={len(images.study_ids)} (studies={len(image_study_ids)}), "
        f"report={len(reports.study_ids)}, indication={len(indications.study_ids)}"
    )
    print(
        f"Queries per run: image/all={runs[0].n_queries}, "
        f"image/has_indication={runs[1].n_queries}, text/has_indication={runs[2].n_queries}"
    )
    print(
        f"Labels: {len(label_names)}; folds: {fold_values}; top_k={args.top_k}; "
        f"bootstrap={args.n_bootstrap}; seed={args.seed}"
    )
    print("Rarest 8 labels:", ", ".join(rarest_names))
    print()

    print("Random-retrieval expectation (precision@10 = relevant candidates / candidates):")
    header = f"{'label':30s} {'n_pos':>6s} {'prev':>7s}"
    for run in runs:
        header += f"  {run.method + '/' + run.subset:>24s}"
    print(header)
    for label_index, label in enumerate(label_names):
        line = (
            f"{label:30s} {int(prevalence[label_index]):6d} "
            f"{prevalence[label_index] / len(studies):7.3f}"
        )
        for run in runs:
            line += f"  {random_precision(run, label_index):24.4f}"
        print(line)
    print()

    print("Macro results (95% bootstrap CI over query studies):")
    header = (
        f"{'method':6s} {'subset':16s} {'n_q':>5s} {'group':15s} "
        f"{'P@10':>18s} {'R@10':>18s} {'MAP':>18s}"
    )
    print(header)
    for run in runs:
        for group_name in ("macro_all_17", "macro_rarest8"):
            cells = []
            for metric in METRICS:
                row = results[
                    (results["label"] == group_name)
                    & (results["method"] == run.method)
                    & (results["subset"] == run.subset)
                    & (results["metric"] == metric)
                ].iloc[0]
                cells.append(
                    f"{row['value']:.4f} [{row['ci_low']:.4f},{row['ci_high']:.4f}]"
                )
            print(
                f"{run.method:6s} {run.subset:16s} {run.n_queries:5d} {group_name:15s} "
                + " ".join(f"{cell:>18s}" for cell in cells)
            )
    print()
    print(f"Wrote {args.results_csv} ({len(results)} rows) in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
