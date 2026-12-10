"""Image + text fusion diagnostics for leave-fold-out study retrieval.

Protocol is the same as ``src/eval/run_baselines.py`` and
``src/eval/diagnostics.py``: leave one study fold out, score only queries
positive for a label, require at least one relevant candidate, and report
precision@10, recall@10 (hit) and average precision with study-level bootstrap
CIs (seed 42, 1,000 resamples).  Everything is computed in numpy from the
existing embedding artifacts; the local Qdrant store is not opened.

Centering
---------
For every outer fold k, the mean embedding of the non-query-fold items is
subtracted from the images, indication vectors and report vectors separately,
then each centered vector is L2-renormalized.  The image query is the centered
study vector, i.e. ``normalize(mean(F, L) - mu_image)`` where ``mean(F, L)`` is
the same normalized per-view mean used by the earlier diagnostics; this
reproduces the ``image_mean_centered`` variant (macro P@10 0.1849).

Arms
----
1. ``image_centered``: centered image query against centered candidate images,
   max score per candidate study.
2. ``text_centered``: centered indication query against centered candidate
   report embeddings, on the has_indication query set.
3. ``fusion``: z-score image and text scores over the candidate set, then
   ``(1 - a) * z_img + a * z_text``.  Queries without an indication use a = 0.
   ``a`` is selected per outer fold from ``ALPHA_GRID`` with an inner split:
   queries from fold ``(k + 1) % n_folds`` are scored against the remaining
   three folds, and the value maximizing macro MAP is kept.
4. ``ORACLE``: LEAKY BY CONSTRUCTION.  The query uses the study's own report
   embedding instead of its indication, with the same z-score fusion and the
   per-fold ``a`` selected in arm 3.

The paired difference ``fusion - image_centered`` is bootstrapped over query
studies (macro MAP over all 17 labels and rarest-8 P@10).  The fixed-alpha
sensitivity curve is pooled over outer folds with no tuning.

Reads existing artifacts; writes ``results/fusion.csv`` only.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.labeler import label_dataframe
from src.eval.diagnostics import (
    evaluate_variant,
    group_max,
    normalize_rows,
    summarize_run,
)
from src.eval.run_baselines import (
    METRICS,
    TOP_K,
    CollectionVectors,
    label_matrix,
    study_image_vectors,
)

DEFAULT_IMAGE_EMB_DIR = Path("data/embeddings")
DEFAULT_VIEWS_CSV = Path("data/processed/image_views.csv")
DEFAULT_FOLDS_CSV = Path("data/processed/folds.csv")
DEFAULT_STUDIES_PARQUET = Path("data/processed/studies.parquet")
DEFAULT_TEXT_DIR = Path("data/embeddings/text")
DEFAULT_RESULTS_CSV = Path("results/fusion.csv")
N_BOOTSTRAP = 1000
SEED = 42
ALPHA_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)
METRIC_ARRAYS = {"precision@10": "p10", "recall@10": "hit10", "map": "ap"}


@dataclass
class FoldContext:
    """Centered candidate pool for one outer or inner fold split."""

    candidate_folds: tuple[int, ...]
    image_candidate_studies: np.ndarray
    image_candidate_codes: np.ndarray
    image_mean: np.ndarray
    image_centered: np.ndarray
    report_candidate_ids: np.ndarray
    report_centered: np.ndarray
    report_mean: np.ndarray
    report_candidate_pos: dict[str, int]
    indication_mean: np.ndarray
    fusion_report_cols: np.ndarray


def load_image_rows(
    emb_dir: Path, views_csv: Path, folds_csv: Path
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load all image batch vectors plus their study, view and fold labels."""
    vector_paths = sorted(emb_dir.glob("images_batch_*.npy"))
    if not vector_paths:
        raise FileNotFoundError(f"no images_batch_*.npy files found in {emb_dir}")

    batches: list[np.ndarray] = []
    image_ids: list[str] = []
    for vector_path in vector_paths:
        ids_path = vector_path.with_name(f"{vector_path.stem}_ids.txt")
        if not ids_path.is_file():
            raise FileNotFoundError(f"missing ID list for {vector_path.name}: {ids_path}")
        vectors = np.load(vector_path)
        batch_ids = ids_path.read_text(encoding="utf-8").splitlines()
        if len(batch_ids) != len(vectors):
            raise RuntimeError(
                f"{vector_path.name}: {len(vectors)} vectors but {len(batch_ids)} ids"
            )
        batches.append(vectors)
        image_ids.extend(batch_ids)

    if len(set(image_ids)) != len(image_ids):
        raise RuntimeError("duplicate image ids across embedding batches")
    vectors = np.vstack(batches).astype(np.float32)
    if vectors.shape[1] != 512:
        raise RuntimeError(f"expected 512-d image vectors, got {vectors.shape[1]}")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-4):
        raise RuntimeError("image embeddings are not L2-normalized")

    views = pd.read_csv(views_csv)
    view_by_id = dict(
        zip(views["image_id"].astype(str), views["view"].astype(str), strict=False)
    )
    study_by_id = dict(
        zip(views["image_id"].astype(str), views["study_id"].astype(str), strict=False)
    )
    missing = [image_id for image_id in image_ids if image_id not in view_by_id]
    if missing:
        raise RuntimeError(f"{len(missing)} image ids are missing from {views_csv}")

    study_ids = np.array([study_by_id[image_id] for image_id in image_ids], dtype=object)
    view_values = np.array([view_by_id[image_id] for image_id in image_ids], dtype=object)

    folds = pd.read_csv(folds_csv)
    fold_by_study = dict(
        zip(folds["study_id"].astype(str), folds["fold"].astype(int), strict=False)
    )
    missing_folds = sorted({study_id for study_id in study_ids if study_id not in fold_by_study})
    if missing_folds:
        raise RuntimeError(f"{len(missing_folds)} image studies have no fold")

    row_folds = np.array([fold_by_study[study_id] for study_id in study_ids], dtype=np.int16)
    return image_ids, study_ids, view_values, row_folds, vectors


def load_text_table(directory: Path) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Load a text embedding table, aligning vectors with study ids by ``row``."""
    vectors = np.load(directory / "embeddings.npy").astype(np.float32)
    index = pd.read_parquet(directory / "index.parquet")
    if "row" not in index.columns:
        raise RuntimeError(f"{directory}: index has no row column")
    rows = index["row"].to_numpy(dtype=np.int64)
    ids = index["study_id"].astype(str).to_numpy()
    if not np.array_equal(np.sort(rows), np.arange(len(rows))):
        raise RuntimeError(f"{directory}: row column is not a permutation")
    order = np.argsort(rows)
    ids = ids[order]
    vectors = vectors[rows[order]]
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-4):
        raise RuntimeError(f"{directory}: vectors are not L2-normalized")
    if len(set(ids.tolist())) != len(ids):
        raise RuntimeError(f"{directory}: duplicate study ids")
    position = {study_id: row for row, study_id in enumerate(ids)}
    return ids, vectors, position


def build_context(
    candidate_folds: tuple[int, ...],
    image_study_ids_per_row: np.ndarray,
    image_row_folds: np.ndarray,
    image_vectors: np.ndarray,
    report_ids: np.ndarray,
    report_vectors: np.ndarray,
    report_folds: np.ndarray,
    indication_vectors: np.ndarray,
    indication_folds: np.ndarray,
) -> FoldContext:
    """Center every modality on the candidate folds and cache the corpus."""
    candidate_set = set(int(fold) for fold in candidate_folds)
    candidate_mask = np.isin(image_row_folds, list(candidate_set))
    image_rows = np.flatnonzero(candidate_mask)

    image_mean = image_vectors[image_rows].astype(np.float64).mean(axis=0)
    image_centered = normalize_rows(
        image_vectors[image_rows].astype(np.float64) - image_mean
    )

    image_candidate_studies = np.array(
        sorted(set(image_study_ids_per_row[image_rows])), dtype=object
    )
    image_candidate_codes = np.searchsorted(
        image_candidate_studies, image_study_ids_per_row[image_rows]
    )

    report_mask = np.isin(report_folds, list(candidate_set))
    report_rows = np.flatnonzero(report_mask)
    report_mean = report_vectors[report_rows].astype(np.float64).mean(axis=0)
    # Reorder to the sorted candidate ids so scores/columns stay aligned.
    report_candidate_ids = np.array(sorted(report_ids[report_rows].tolist()), dtype=object)
    report_position_all = {study_id: row for row, study_id in enumerate(report_ids)}
    report_candidate_rows = np.array(
        [report_position_all[study_id] for study_id in report_candidate_ids], dtype=np.int64
    )
    report_centered = normalize_rows(
        report_vectors[report_candidate_rows].astype(np.float64) - report_mean
    )
    report_candidate_pos = {
        study_id: row for row, study_id in enumerate(report_candidate_ids)
    }

    indication_rows = np.flatnonzero(np.isin(indication_folds, list(candidate_set)))
    indication_mean = (
        indication_vectors[indication_rows].astype(np.float64).mean(axis=0)
    )

    missing = [
        study_id
        for study_id in image_candidate_studies
        if study_id not in report_candidate_pos
    ]
    if missing:
        raise RuntimeError(f"{len(missing)} image candidate studies have no report vector")
    fusion_report_cols = np.array(
        [report_candidate_pos[study_id] for study_id in image_candidate_studies],
        dtype=np.int64,
    )

    return FoldContext(
        candidate_folds=tuple(sorted(candidate_set)),
        image_candidate_studies=image_candidate_studies,
        image_candidate_codes=image_candidate_codes,
        image_mean=image_mean,
        image_centered=image_centered,
        report_candidate_ids=report_candidate_ids,
        report_centered=report_centered,
        report_mean=report_mean,
        report_candidate_pos=report_candidate_pos,
        indication_mean=indication_mean,
        fusion_report_cols=fusion_report_cols,
    )


def image_scores(
    context: FoldContext,
    query_ids: list[str],
    image_study_pos: dict[str, int],
    image_study_vectors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Centered study vectors against centered candidate images, max per study."""
    query_rows = np.array([image_study_pos[study_id] for study_id in query_ids], dtype=np.int64)
    queries = normalize_rows(
        image_study_vectors[query_rows].astype(np.float64) - context.image_mean
    )
    raw = queries @ context.image_centered.T
    maxed, group_codes = group_max(raw, context.image_candidate_codes)
    return context.image_candidate_studies[group_codes], maxed


def indication_scores(
    context: FoldContext,
    query_ids: list[str],
    indication_pos: dict[str, int],
    indication_vectors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centered indication queries against centered candidate reports."""
    present = np.array([study_id in indication_pos for study_id in query_ids])
    queries = np.zeros((len(query_ids), indication_vectors.shape[1]), dtype=np.float64)
    if present.any():
        rows = np.array(
            [indication_pos[study_id] for study_id in query_ids if study_id in indication_pos],
            dtype=np.int64,
        )
        queries[present] = normalize_rows(
            indication_vectors[rows].astype(np.float64) - context.indication_mean
        )
    scores = queries @ context.report_centered.T
    return context.report_candidate_ids, scores, present


def report_scores(
    context: FoldContext,
    query_ids: list[str],
    report_pos: dict[str, int],
    report_vectors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Centered own-report queries against centered candidate reports (oracle)."""
    rows = np.array([report_pos[study_id] for study_id in query_ids], dtype=np.int64)
    queries = normalize_rows(
        report_vectors[rows].astype(np.float64) - context.report_mean
    )
    scores = queries @ context.report_centered.T
    return context.report_candidate_ids, scores


def zscore_rows(scores: np.ndarray) -> np.ndarray:
    """Z-score each query's candidate scores; constant rows become zero."""
    mean = scores.mean(axis=1, keepdims=True)
    std = scores.std(axis=1, keepdims=True)
    return (scores - mean) / np.where(std > 0, std, 1.0)


def fusion_scores(
    context: FoldContext,
    query_ids: list[str],
    alpha: float,
    oracle: bool,
    image_study_pos: dict[str, int],
    image_study_vectors: np.ndarray,
    indication_pos: dict[str, int],
    indication_vectors: np.ndarray,
    report_pos: dict[str, int],
    report_vectors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend z-scored image and text scores for one query batch."""
    candidate_ids, image_raw = image_scores(
        context, query_ids, image_study_pos, image_study_vectors
    )
    if oracle:
        _, text_raw = report_scores(context, query_ids, report_pos, report_vectors)
        has_indication = np.ones(len(query_ids), dtype=bool)
    else:
        _, text_raw, has_indication = indication_scores(
            context, query_ids, indication_pos, indication_vectors
        )
    text_raw = text_raw[:, context.fusion_report_cols]

    z_image = zscore_rows(image_raw)
    z_text = zscore_rows(text_raw)
    alpha_vector = np.full(len(query_ids), float(alpha))
    if not oracle:
        alpha_vector[~has_indication] = 0.0
    scores = (1.0 - alpha_vector)[:, None] * z_image + alpha_vector[:, None] * z_text
    return candidate_ids, scores


def macro_map_from_scores(
    query_ids: list[str],
    candidate_ids: np.ndarray,
    scores: np.ndarray,
    matrix: np.ndarray,
    study_index: dict[str, int],
    label_names: list[str],
) -> float:
    """Macro MAP over all labels, used only for inner alpha selection."""
    query_labels = matrix[[study_index[study_id] for study_id in query_ids]]
    corpus_labels = matrix[[study_index[str(study_id)] for study_id in candidate_ids]]
    ranking = np.argsort(-scores, axis=1, kind="stable")
    rank_positions = np.arange(1, len(candidate_ids) + 1, dtype=np.float64)
    per_label: list[float] = []
    for label_col in range(len(label_names)):
        relevant = corpus_labels[ranking, label_col]
        relevant_count = relevant.sum(axis=1)
        valid = query_labels[:, label_col] & (relevant_count > 0)
        if not valid.any():
            continue
        precision = np.cumsum(relevant[valid], axis=1) / rank_positions
        average_precision = (precision * relevant[valid]).sum(axis=1) / relevant_count[valid]
        per_label.append(float(average_precision.mean()))
    return float(np.mean(per_label)) if per_label else float("nan")


def macro_metric(
    run,
    label_indices: list[int],
    metric: str,
    counts: np.ndarray,
) -> float:
    """Weighted macro metric for one bootstrap draw (counts per query study)."""
    values = getattr(run, METRIC_ARRAYS[metric])
    per_label: list[float] = []
    for label_col in label_indices:
        mask = run.valid[:, label_col]
        weight = counts[mask]
        total = weight.sum()
        if total == 0:
            continue
        per_label.append(float((weight * values[mask, label_col]).sum() / total))
    return float(np.mean(per_label)) if per_label else float("nan")


def paired_bootstrap_diff(
    run_a,
    run_b,
    label_indices: list[int],
    metric: str,
    rng: np.random.Generator,
    n_bootstrap: int,
) -> tuple[float, float, float]:
    """Paired bootstrap of run_a - run_b over the shared query studies."""
    if run_a.query_ids != run_b.query_ids:
        raise RuntimeError("paired runs do not share the same query studies")
    n_queries = run_a.n_queries
    ones = np.ones(n_queries, dtype=np.float64)
    point = macro_metric(run_a, label_indices, metric, ones) - macro_metric(
        run_b, label_indices, metric, ones
    )

    draws = rng.integers(0, n_queries, size=(n_bootstrap, n_queries))
    differences = np.empty(n_bootstrap, dtype=np.float64)
    for row, sampled in enumerate(draws):
        counts = np.bincount(sampled, minlength=n_queries).astype(np.float64)
        differences[row] = macro_metric(
            run_a, label_indices, metric, counts
        ) - macro_metric(run_b, label_indices, metric, counts)
    low, high = np.percentile(differences, [2.5, 97.5])
    return float(point), float(low), float(high)


def main() -> None:
    parser = argparse.ArgumentParser(description="Image + text fusion retrieval.")
    parser.add_argument("--image-emb-dir", type=Path, default=DEFAULT_IMAGE_EMB_DIR)
    parser.add_argument("--views-csv", type=Path, default=DEFAULT_VIEWS_CSV)
    parser.add_argument("--folds-csv", type=Path, default=DEFAULT_FOLDS_CSV)
    parser.add_argument("--studies-parquet", type=Path, default=DEFAULT_STUDIES_PARQUET)
    parser.add_argument("--text-dir", type=Path, default=DEFAULT_TEXT_DIR)
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_RESULTS_CSV)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    started = time.perf_counter()

    image_ids, image_study_ids_per_row, image_views, image_row_folds, image_vectors = (
        load_image_rows(args.image_emb_dir, args.views_csv, args.folds_csv)
    )
    report_ids, report_vectors, report_pos = load_text_table(args.text_dir / "report")
    indication_ids, indication_vectors, indication_pos = load_text_table(
        args.text_dir / "indication"
    )

    folds = pd.read_csv(args.folds_csv)
    fold_by_study = dict(
        zip(folds["study_id"].astype(str), folds["fold"].astype(int), strict=False)
    )
    fold_values = sorted({int(fold) for fold in fold_by_study.values()})

    studies = pd.read_parquet(args.studies_parquet)
    labeled = label_dataframe(studies)
    label_names = sorted({label for labels in labeled["labels"] for label in labels})
    matrix, study_index = label_matrix(labeled, label_names)
    prevalence = matrix.sum(axis=0)
    rarest = np.argsort(prevalence, kind="stable")[:8]

    report_folds = np.array(
        [fold_by_study[study_id] for study_id in report_ids], dtype=np.int16
    )
    indication_folds = np.array(
        [fold_by_study[study_id] for study_id in indication_ids], dtype=np.int16
    )

    # The study image vector is the same normalized per-view mean used by the
    # earlier diagnostics; centering happens per fold below.
    images_collection = CollectionVectors(
        name="images",
        study_ids=image_study_ids_per_row,
        folds=image_row_folds,
        vectors=image_vectors,
        views=image_views,
    )
    image_study_ids, image_study_vectors = study_image_vectors(images_collection)
    image_study_ids = np.array(image_study_ids, dtype=object)
    image_study_pos = {
        study_id: row for row, study_id in enumerate(image_study_ids.tolist())
    }

    all_image_ids = image_study_ids.tolist()
    indicated_image_ids = [
        study_id for study_id in all_image_ids if study_id in indication_pos
    ]
    text_query_ids = indication_ids.tolist()

    missing_labels = [
        study_id
        for study_id in set(all_image_ids) | set(text_query_ids)
        if study_id not in study_index
    ]
    if missing_labels:
        raise RuntimeError(f"{len(missing_labels)} studies are missing labels")

    # Outer contexts: candidate pool is every fold except the query fold.
    contexts = {
        fold: build_context(
            tuple(value for value in fold_values if value != fold),
            image_study_ids_per_row,
            image_row_folds,
            image_vectors,
            report_ids,
            report_vectors,
            report_folds,
            indication_vectors,
            indication_folds,
        )
        for fold in fold_values
    }

    def folds_for(study_ids: list[str]) -> np.ndarray:
        return np.array([fold_by_study[study_id] for study_id in study_ids], dtype=np.int16)

    # Inner alpha selection: outer fold k is held out; queries from fold
    # (k + 1) % n_folds search the remaining three folds.
    alpha_by_fold: dict[int, float] = {}
    tuning_rows: list[dict[str, object]] = []
    n_folds = len(fold_values)
    for outer_fold in fold_values:
        inner_fold = fold_values[(fold_values.index(outer_fold) + 1) % n_folds]
        inner_candidate_folds = tuple(
            value for value in fold_values if value not in (outer_fold, inner_fold)
        )
        inner_context = build_context(
            inner_candidate_folds,
            image_study_ids_per_row,
            image_row_folds,
            image_vectors,
            report_ids,
            report_vectors,
            report_folds,
            indication_vectors,
            indication_folds,
        )
        inner_query_ids = [
            study_id
            for study_id in indicated_image_ids
            if fold_by_study[study_id] == inner_fold
        ]
        _, inner_image = image_scores(
            inner_context, inner_query_ids, image_study_pos, image_study_vectors
        )
        _, inner_text, _ = indication_scores(
            inner_context, inner_query_ids, indication_pos, indication_vectors
        )
        inner_text = inner_text[:, inner_context.fusion_report_cols]
        z_image = zscore_rows(inner_image)
        z_text = zscore_rows(inner_text)

        best_alpha = ALPHA_GRID[0]
        best_map = float("-inf")
        for alpha in ALPHA_GRID:
            blended = (1.0 - alpha) * z_image + alpha * z_text
            value = macro_map_from_scores(
                inner_query_ids,
                inner_context.image_candidate_studies,
                blended,
                matrix,
                study_index,
                label_names,
            )
            if value > best_map:
                best_alpha = alpha
                best_map = value

        alpha_by_fold[outer_fold] = best_alpha
        tuning_rows.append(
            {
                "label": f"fold_{outer_fold}",
                "method": "fusion_tuning",
                "subset": "has_indication",
                "n_queries": len(inner_query_ids),
                "metric": "alpha",
                "value": best_alpha,
                "ci_low": float("nan"),
                "ci_high": float("nan"),
                "alpha": best_alpha,
                "inner_fold": inner_fold,
                "inner_macro_map": best_map,
            }
        )

    def make_image_scorer(query_ids: list[str], query_folds: np.ndarray):
        def scorer(fold: int):
            query_rows = np.flatnonzero(query_folds == fold)
            if query_rows.size == 0:
                return query_rows, np.array([], dtype=object), np.zeros((0, 0))
            batch_ids = [query_ids[row] for row in query_rows]
            candidate_ids, scores = image_scores(
                contexts[fold], batch_ids, image_study_pos, image_study_vectors
            )
            return query_rows, candidate_ids, scores

        return scorer

    def make_text_scorer(query_ids: list[str], query_folds: np.ndarray):
        def scorer(fold: int):
            query_rows = np.flatnonzero(query_folds == fold)
            if query_rows.size == 0:
                return query_rows, np.array([], dtype=object), np.zeros((0, 0))
            batch_ids = [query_ids[row] for row in query_rows]
            candidate_ids, scores, _ = indication_scores(
                contexts[fold], batch_ids, indication_pos, indication_vectors
            )
            return query_rows, candidate_ids, scores

        return scorer

    def make_fusion_scorer(query_ids: list[str], query_folds: np.ndarray, oracle: bool):
        def scorer(fold: int):
            query_rows = np.flatnonzero(query_folds == fold)
            if query_rows.size == 0:
                return query_rows, np.array([], dtype=object), np.zeros((0, 0))
            batch_ids = [query_ids[row] for row in query_rows]
            candidate_ids, scores = fusion_scores(
                contexts[fold],
                batch_ids,
                alpha_by_fold[fold],
                oracle,
                image_study_pos,
                image_study_vectors,
                indication_pos,
                indication_vectors,
                report_pos,
                report_vectors,
            )
            return query_rows, candidate_ids, scores

        return scorer

    runs = []
    for subset, query_ids in (("all", all_image_ids), ("has_indication", indicated_image_ids)):
        runs.append(
            evaluate_variant(
                "image_centered",
                subset,
                query_ids,
                folds_for(query_ids),
                matrix,
                study_index,
                label_names,
                fold_values,
                make_image_scorer(query_ids, folds_for(query_ids)),
                top_k=args.top_k,
            )
        )
    runs.append(
        evaluate_variant(
            "text_centered",
            "has_indication",
            text_query_ids,
            folds_for(text_query_ids),
            matrix,
            study_index,
            label_names,
            fold_values,
            make_text_scorer(text_query_ids, folds_for(text_query_ids)),
            top_k=args.top_k,
        )
    )
    for subset, query_ids in (("all", all_image_ids), ("has_indication", indicated_image_ids)):
        runs.append(
            evaluate_variant(
                "fusion",
                subset,
                query_ids,
                folds_for(query_ids),
                matrix,
                study_index,
                label_names,
                fold_values,
                make_fusion_scorer(query_ids, folds_for(query_ids), oracle=False),
                top_k=args.top_k,
            )
        )
        runs.append(
            evaluate_variant(
                "ORACLE",
                subset,
                query_ids,
                folds_for(query_ids),
                matrix,
                study_index,
                label_names,
                fold_values,
                make_fusion_scorer(query_ids, folds_for(query_ids), oracle=True),
                top_k=args.top_k,
            )
        )

    rng = np.random.default_rng(args.seed)
    rows: list[dict[str, object]] = []
    for run in runs:
        rows.extend(summarize_run(run, rng, label_names, rarest, args.n_bootstrap))

    # Paired fusion - image-only differences.
    run_by_key = {(run.method, run.subset): run for run in runs}
    paired_rows: list[dict[str, object]] = []
    for subset in ("all", "has_indication"):
        fusion_run = run_by_key[("fusion", subset)]
        image_run = run_by_key[("image_centered", subset)]
        for label_group, label_indices, metric, metric_name in (
            (
                "macro_all_17",
                list(range(len(label_names))),
                "map",
                "delta_map",
            ),
            (
                "macro_rarest8",
                rarest.tolist(),
                "precision@10",
                "delta_precision@10",
            ),
        ):
            value, low, high = paired_bootstrap_diff(
                fusion_run,
                image_run,
                label_indices,
                metric,
                rng,
                args.n_bootstrap,
            )
            paired_rows.append(
                {
                    "label": label_group,
                    "method": "fusion_minus_image",
                    "subset": subset,
                    "n_queries": fusion_run.n_queries,
                    "metric": metric_name,
                    "value": value,
                    "ci_low": low,
                    "ci_high": high,
                    "alpha": float("nan"),
                }
            )
    rows.extend(paired_rows)

    for row in tuning_rows:
        rows.append(
            {
                "label": row["label"],
                "method": "fusion_tuning",
                "subset": row["subset"],
                "n_queries": row["n_queries"],
                "metric": "alpha",
                "value": row["value"],
                "ci_low": float("nan"),
                "ci_high": float("nan"),
                "alpha": row["value"],
            }
        )
        rows.append(
            {
                "label": row["label"],
                "method": "fusion_tuning",
                "subset": row["subset"],
                "n_queries": row["n_queries"],
                "metric": "inner_macro_map",
                "value": row["inner_macro_map"],
                "ci_low": float("nan"),
                "ci_high": float("nan"),
                "alpha": row["value"],
            }
        )

    # Fixed-alpha sensitivity, pooled over outer folds (no tuning).
    sensitivity_rows: list[dict[str, object]] = []
    for alpha in ALPHA_GRID:
        for subset, query_ids in (
            ("all", all_image_ids),
            ("has_indication", indicated_image_ids),
        ):
            query_folds = folds_for(query_ids)

            def fixed_scorer(fold: int, query_ids=query_ids, query_folds=query_folds, alpha=alpha):
                query_rows = np.flatnonzero(query_folds == fold)
                if query_rows.size == 0:
                    return query_rows, np.array([], dtype=object), np.zeros((0, 0))
                batch_ids = [query_ids[row] for row in query_rows]
                candidate_ids, scores = fusion_scores(
                    contexts[fold],
                    batch_ids,
                    alpha,
                    False,
                    image_study_pos,
                    image_study_vectors,
                    indication_pos,
                    indication_vectors,
                    report_pos,
                    report_vectors,
                )
                return query_rows, candidate_ids, scores

            run = evaluate_variant(
                "fusion_sensitivity",
                subset,
                query_ids,
                query_folds,
                matrix,
                study_index,
                label_names,
                fold_values,
                fixed_scorer,
                top_k=args.top_k,
            )
            ones = np.ones(run.n_queries, dtype=np.float64)
            for group_name, label_indices in (
                ("macro_all_17", list(range(len(label_names)))),
                ("macro_rarest8", rarest.tolist()),
            ):
                value = macro_metric(run, label_indices, "map", ones)
                sensitivity_rows.append(
                    {
                        "label": group_name,
                        "method": "fusion_sensitivity",
                        "subset": subset,
                        "n_queries": run.n_queries,
                        "metric": "map",
                        "value": value,
                        "ci_low": float("nan"),
                        "ci_high": float("nan"),
                        "alpha": alpha,
                    }
                )
    rows.extend(sensitivity_rows)

    results = pd.DataFrame(rows)
    for column in ("value", "ci_low", "ci_high"):
        results[column] = results[column].round(6)
    args.results_csv.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.results_csv, index=False)

    # ---------------- printed report ----------------
    print(
        f"Images: {len(image_ids)} points, {len(all_image_ids)} studies; "
        f"reports: {len(report_ids)}; indications: {len(indication_ids)}"
    )
    print(
        f"Labels: {len(label_names)}; folds: {fold_values}; top_k={args.top_k}; "
        f"bootstrap={args.n_bootstrap}; seed={args.seed}"
    )
    print("Rarest 8:", ", ".join(label_names[i] for i in rarest))
    print(
        f"Query sets: all={len(all_image_ids)} image studies, "
        f"has_indication={len(indicated_image_ids)} image studies "
        f"(text={len(text_query_ids)} indicated studies)"
    )
    print(
        "Note: text_centered is defined only on has_indication; the 66 indicated "
        "studies without image vectors are absent from the image/fusion arms."
    )
    print()

    print("Alpha selected per outer fold (inner split, indicated queries, macro MAP):")
    print(f"{'outer':>5s} {'inner':>5s} {'n_inner':>7s} {'alpha':>6s} {'inner_macro_MAP':>16s}")
    for row in tuning_rows:
        print(
            f"{int(str(row['label']).split('_')[1]):5d} {int(row['inner_fold']):5d} "
            f"{int(row['n_queries']):7d} {float(row['value']):6.1f} "
            f"{float(row['inner_macro_map']):16.4f}"
        )
    print()

    print("Macro retrieval (95% bootstrap CI over query studies):")
    header = (
        f"{'method':16s} {'subset':16s} {'n_q':>5s} {'group':15s} "
        f"{'P@10':>20s} {'R@10 (hit)':>20s} {'MAP':>20s}"
    )
    print(header)
    for run in runs:
        for group_name in ("macro_all_17", "macro_rarest8"):
            cells = []
            for metric in METRICS:
                row = results[
                    (results["method"] == run.method)
                    & (results["subset"] == run.subset)
                    & (results["label"] == group_name)
                    & (results["metric"] == metric)
                ].iloc[0]
                cells.append(
                    f"{row['value']:.4f} [{row['ci_low']:.4f},{row['ci_high']:.4f}]"
                )
            print(
                f"{run.method:16s} {run.subset:16s} {run.n_queries:5d} "
                f"{group_name:15s} " + " ".join(f"{cell:>20s}" for cell in cells)
            )
    print()

    print("Paired difference fusion - image_centered (95% bootstrap CI over query studies):")
    print(f"{'subset':16s} {'group':15s} {'metric':22s} {'delta':>9s}  95% CI")
    for row in paired_rows:
        print(
            f"{row['subset']:16s} {row['label']:15s} {row['metric']:22s} "
            f"{row['value']:+9.4f}  [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]"
        )
    print()

    print("Per-label precision@10 for image_centered / fusion / ORACLE:")
    for subset in ("all", "has_indication"):
        print(f"\n  subset = {subset}")
        print(f"  {'label':32s} {'n_q':>5s} {'image':>9s} {'fusion':>9s} {'ORACLE':>9s}")
        for label_col, label in enumerate(label_names):
            cells = []
            for method in ("image_centered", "fusion", "ORACLE"):
                row = results[
                    (results["method"] == method)
                    & (results["subset"] == subset)
                    & (results["label"] == label)
                    & (results["metric"] == "precision@10")
                ].iloc[0]
                cells.append(f"{row['value']:9.4f}")
            n_queries = int(
                results[
                    (results["method"] == "image_centered")
                    & (results["subset"] == subset)
                    & (results["label"] == label)
                    & (results["metric"] == "precision@10")
                ]["n_queries"].iloc[0]
            )
            print(f"  {label:32s} {n_queries:5d} " + " ".join(cells))
    print()

    print("Sensitivity: fixed alpha, pooled outer folds, no tuning (macro MAP):")
    print(f"{'alpha':>6s} {'all:17':>9s} {'all:r8':>9s} {'has_ind:17':>11s} {'has_ind:r8':>11s}")
    for alpha in ALPHA_GRID:
        cells = []
        for subset in ("all", "has_indication"):
            for group_name in ("macro_all_17", "macro_rarest8"):
                row = results[
                    (results["method"] == "fusion_sensitivity")
                    & (results["subset"] == subset)
                    & (results["label"] == group_name)
                    & (results["alpha"] == alpha)
                ].iloc[0]
                cells.append(float(row["value"]))
        print(
            f"{alpha:6.1f} {cells[0]:9.4f} {cells[1]:9.4f} "
            f"{cells[2]:11.4f} {cells[3]:11.4f}"
        )
    print()

    print(
        f"Wrote {args.results_csv} ({len(results)} rows) in "
        f"{time.perf_counter() - started:.1f}s"
    )


if __name__ == "__main__":
    main()
