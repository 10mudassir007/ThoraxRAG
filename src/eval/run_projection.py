"""Whitened and supervised projection diagnostics for study retrieval.

Protocol is the same as ``src/eval/run_fusion.py``: leave one study fold out,
rank candidate studies, ignore the query study, score only queries positive for
a label, require at least one relevant candidate, and report precision@10,
recall@10 (hit) and average precision with study-level bootstrap CIs (seed 42,
1,000 resamples).  All retrieval is computed in numpy from the existing image
embedding batches; the local Qdrant store is not opened.

Centered image baseline
-----------------------
Exactly the ``image_centered`` arm from ``run_fusion.py``: per outer fold k,
subtract the mean raw image embedding of the non-query folds from the image
points and from each study's normalized per-view mean, re-normalize, and take
the maximum candidate-image score per study.

Arm 1: whitened
---------------
Per outer fold k, fit a PCA on the centered study vectors of the non-query
folds, remove the top 3 components, and retain components explaining 95% of the
post-top-3 variance.  The retained components are whitened and each projected
study vector is L2-normalized.  Query studies are projected out of sample.

Arm 2: supervised projection
----------------------------
Per outer fold k, fit one L2-regularized logistic regression per label on the
centered study vectors of the four non-query folds.  A study's retrieval vector
is the 17-d logit vector (one decision-function value per label),
L2-normalized.  Query vectors use the model trained on all four non-query
folds.  Candidate vectors are cross-fit: every candidate in a non-query fold is
scored by a model trained on the other three non-query folds (inner
leave-one-fold-out), so no candidate logits are in-sample.  This is stated in
the printed output.

Outputs
-------
``results/projection.csv`` with per-label and macro rows for the centered
baseline, whitened arm and supervised arm, plus paired differences against the
baseline for macro MAP and rarest-8 P@10.
"""

from __future__ import annotations

import argparse
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from src.data.labeler import label_dataframe
from src.eval.diagnostics import (
    evaluate_variant,
    group_max,
    normalize_rows,
    summarize_run,
)
from src.eval.run_baselines import (
    TOP_K,
    CollectionVectors,
    label_matrix,
    study_image_vectors,
)
from src.eval.run_fusion import load_image_rows, paired_bootstrap_diff

DEFAULT_IMAGE_EMB_DIR = Path("data/embeddings")
DEFAULT_VIEWS_CSV = Path("data/processed/image_views.csv")
DEFAULT_FOLDS_CSV = Path("data/processed/folds.csv")
DEFAULT_STUDIES_PARQUET = Path("data/processed/studies.parquet")
DEFAULT_RESULTS_CSV = Path("results/projection.csv")
N_BOOTSTRAP = 1000
SEED = 42
PCA_REMOVE_TOP = 3
PCA_VARIANCE = 0.95
PROBE_C = 1.0
PROBE_MAX_ITER = 2000


@dataclass
class ImageContext:
    """Centered image corpus for one outer fold."""

    image_mean: np.ndarray
    image_centered: np.ndarray
    candidate_studies: np.ndarray
    candidate_codes: np.ndarray


@dataclass
class PCAWhiten:
    """Fit state for the retained, whitened PCA projection."""

    mean: np.ndarray
    components: np.ndarray
    scales: np.ndarray
    n_components: int
    top3_variance: float
    kept_variance_post: float
    kept_variance_total: float

    def transform(self, vectors: np.ndarray) -> np.ndarray:
        projected = (vectors - self.mean) @ self.components.T
        projected *= self.scales
        return normalize_rows(projected)


def build_image_context(
    fold: int,
    image_study_ids_per_row: np.ndarray,
    image_row_folds: np.ndarray,
    image_vectors: np.ndarray,
) -> ImageContext:
    """Center the candidate images on the non-query folds."""
    candidate_rows = np.flatnonzero(image_row_folds != fold)
    image_mean = image_vectors[candidate_rows].astype(np.float64).mean(axis=0)
    image_centered = normalize_rows(
        image_vectors[candidate_rows].astype(np.float64) - image_mean
    )
    candidate_studies = np.array(
        sorted(set(image_study_ids_per_row[candidate_rows])), dtype=object
    )
    candidate_codes = np.searchsorted(
        candidate_studies, image_study_ids_per_row[candidate_rows]
    )
    return ImageContext(
        image_mean=image_mean,
        image_centered=image_centered,
        candidate_studies=candidate_studies,
        candidate_codes=candidate_codes,
    )


def fit_pca_whiten(
    training_vectors: np.ndarray,
    remove_top: int = PCA_REMOVE_TOP,
    variance: float = PCA_VARIANCE,
) -> PCAWhiten:
    """Fit PCA, drop the top components, keep 95% of the remaining variance."""
    mean = training_vectors.mean(axis=0)
    centered = training_vectors - mean
    covariance = centered.T @ centered / max(len(training_vectors) - 1, 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    eigenvectors = eigenvectors[:, order]

    total_variance = float(eigenvalues.sum())
    if total_variance <= 0:
        raise RuntimeError("PCA received a zero-variance training matrix")
    top_variance = float(eigenvalues[:remove_top].sum())
    remaining = eigenvalues[remove_top:]
    remaining_total = float(remaining.sum())
    if remaining_total <= 0:
        raise RuntimeError("no variance remains after removing the top components")

    cumulative = np.cumsum(remaining) / remaining_total
    n_keep = int(np.searchsorted(cumulative, variance) + 1)
    n_keep = min(max(n_keep, 1), len(remaining))

    components = eigenvectors[:, remove_top : remove_top + n_keep].T
    scales = 1.0 / np.sqrt(np.maximum(remaining[:n_keep], 1e-12))
    return PCAWhiten(
        mean=mean,
        components=components,
        scales=scales,
        n_components=n_keep,
        top3_variance=top_variance / total_variance,
        kept_variance_post=float(remaining[:n_keep].sum() / remaining_total),
        kept_variance_total=float(remaining[:n_keep].sum() / total_variance),
    )


def fit_logistic(
    features: np.ndarray, target: np.ndarray, seed: int
) -> tuple[LogisticRegression | None, float, int]:
    """Fit one balanced L2 logistic regression; handle a single-class target."""
    if len(np.unique(target)) < 2:
        constant = 20.0 if bool(target[0]) else -20.0
        return None, constant, 0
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


def predict_logits(
    model: LogisticRegression | None, constant: float, features: np.ndarray
) -> np.ndarray:
    """Decision-function logits, or a constant for a single-class fallback."""
    if model is None:
        return np.full(features.shape[0], constant, dtype=np.float64)
    return np.asarray(model.decision_function(features), dtype=np.float64)


def supervised_embeddings(
    centered_vectors: np.ndarray,
    labels: np.ndarray,
    study_folds: np.ndarray,
    outer_fold: int,
    fold_values: list[int],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (query embeddings, candidate embeddings, non-converged fits).

    Candidate logits are cross-fit with an inner leave-one-fold-out over the
    four non-query folds.  Query logits use the model trained on all four.
    """
    train_folds = [fold for fold in fold_values if fold != outer_fold]
    query_rows = np.flatnonzero(study_folds == outer_fold)
    candidate_rows = np.flatnonzero(np.isin(study_folds, train_folds))
    candidate_position = {
        int(study_row): position for position, study_row in enumerate(candidate_rows)
    }

    n_labels = labels.shape[1]
    query_logits = np.zeros((len(query_rows), n_labels), dtype=np.float64)
    candidate_logits = np.zeros((len(candidate_rows), n_labels), dtype=np.float64)
    non_converged = 0

    # Query models: trained on all four non-query folds.
    for label_col in range(n_labels):
        model, constant, warnings_count = fit_logistic(
            centered_vectors[candidate_rows],
            labels[candidate_rows, label_col],
            seed,
        )
        non_converged += warnings_count
        query_logits[:, label_col] = predict_logits(
            model, constant, centered_vectors[query_rows]
        )

    # Candidate models: leave each non-query fold out of the three-fold training set.
    for inner_fold in train_folds:
        inner_train_folds = [fold for fold in train_folds if fold != inner_fold]
        inner_train_rows = np.flatnonzero(np.isin(study_folds, inner_train_folds))
        inner_test_rows = np.flatnonzero(study_folds == inner_fold)
        test_positions = np.array(
            [candidate_position[int(row)] for row in inner_test_rows], dtype=np.int64
        )
        for label_col in range(n_labels):
            model, constant, warnings_count = fit_logistic(
                centered_vectors[inner_train_rows],
                labels[inner_train_rows, label_col],
                seed,
            )
            non_converged += warnings_count
            candidate_logits[test_positions, label_col] = predict_logits(
                model, constant, centered_vectors[inner_test_rows]
            )

    return (
        normalize_rows(query_logits),
        normalize_rows(candidate_logits),
        non_converged,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Whitened and supervised projections.")
    parser.add_argument("--image-emb-dir", type=Path, default=DEFAULT_IMAGE_EMB_DIR)
    parser.add_argument("--views-csv", type=Path, default=DEFAULT_VIEWS_CSV)
    parser.add_argument("--folds-csv", type=Path, default=DEFAULT_FOLDS_CSV)
    parser.add_argument("--studies-parquet", type=Path, default=DEFAULT_STUDIES_PARQUET)
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_RESULTS_CSV)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--seed", type=int, default=SEED)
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
    fold_values = sorted({int(fold) for fold in fold_by_study.values()})

    studies = pd.read_parquet(args.studies_parquet)
    labeled = label_dataframe(studies)
    label_names = sorted({label for labels in labeled["labels"] for label in labels})
    matrix, study_index = label_matrix(labeled, label_names)
    prevalence = matrix.sum(axis=0)
    rarest = np.argsort(prevalence, kind="stable")[:8]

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
    image_study_folds = np.array(
        [fold_by_study[study_id] for study_id in image_study_ids], dtype=np.int16
    )
    labels = matrix[[study_index[study_id] for study_id in image_study_ids]]
    query_ids = image_study_ids.tolist()
    query_folds = np.array(
        [fold_by_study[study_id] for study_id in query_ids], dtype=np.int16
    )

    contexts = {
        fold: build_image_context(
            fold, image_study_ids_per_row, image_row_folds, image_vectors
        )
        for fold in fold_values
    }

    def make_baseline_scorer():
        def scorer(fold: int):
            query_rows = np.flatnonzero(query_folds == fold)
            if query_rows.size == 0:
                return query_rows, np.array([], dtype=object), np.zeros((0, 0))
            batch_ids = [query_ids[row] for row in query_rows]
            query_vectors = normalize_rows(
                image_study_vectors[
                    [image_study_pos[study_id] for study_id in batch_ids]
                ].astype(np.float64)
                - contexts[fold].image_mean
            )
            raw = query_vectors @ contexts[fold].image_centered.T
            maxed, group_codes = group_max(raw, contexts[fold].candidate_codes)
            return (
                query_rows,
                contexts[fold].candidate_studies[group_codes],
                maxed,
            )

        return scorer

    def make_embedding_scorer(embeddings_by_fold: dict[int, np.ndarray]):
        def scorer(fold: int):
            query_rows = np.flatnonzero(query_folds == fold)
            if query_rows.size == 0:
                return query_rows, np.array([], dtype=object), np.zeros((0, 0))
            candidate_rows = np.flatnonzero(image_study_folds != fold)
            embedding_rows = np.array(
                [image_study_pos[query_ids[row]] for row in query_rows], dtype=np.int64
            )
            embeddings = embeddings_by_fold[fold]
            scores = embeddings[embedding_rows] @ embeddings[candidate_rows].T
            return query_rows, image_study_ids[candidate_rows], scores

        return scorer

    baseline_run = evaluate_variant(
        "image_centered",
        "all",
        query_ids,
        query_folds,
        matrix,
        study_index,
        label_names,
        fold_values,
        make_baseline_scorer(),
        top_k=args.top_k,
    )

    whitened_by_fold: dict[int, np.ndarray] = {}
    pca_info: list[dict[str, object]] = []
    for fold in fold_values:
        candidate_rows = np.flatnonzero(image_study_folds != fold)
        centered_study = normalize_rows(
            image_study_vectors.astype(np.float64) - contexts[fold].image_mean
        )
        pca = fit_pca_whiten(centered_study[candidate_rows])
        whitened_by_fold[fold] = pca.transform(centered_study)
        pca_info.append(
            {
                "fold": fold,
                "n_train": len(candidate_rows),
                "n_query": int((image_study_folds == fold).sum()),
                "n_components": pca.n_components,
                "top3_variance": pca.top3_variance,
                "kept_variance_post": pca.kept_variance_post,
                "kept_variance_total": pca.kept_variance_total,
            }
        )

    whitened_run = evaluate_variant(
        "whitened",
        "all",
        query_ids,
        query_folds,
        matrix,
        study_index,
        label_names,
        fold_values,
        make_embedding_scorer(whitened_by_fold),
        top_k=args.top_k,
    )

    supervised_by_fold: dict[int, np.ndarray] = {}
    supervised_non_converged = 0
    for fold in fold_values:
        centered_study = normalize_rows(
            image_study_vectors.astype(np.float64) - contexts[fold].image_mean
        )
        candidate_rows = np.flatnonzero(image_study_folds != fold)
        query_rows = np.flatnonzero(image_study_folds == fold)
        query_embeddings, candidate_embeddings, non_converged = supervised_embeddings(
            centered_study,
            labels,
            image_study_folds,
            fold,
            fold_values,
            args.seed,
        )
        supervised_non_converged += non_converged
        combined = np.zeros((len(image_study_ids), labels.shape[1]), dtype=np.float64)
        combined[query_rows] = query_embeddings
        combined[candidate_rows] = candidate_embeddings
        supervised_by_fold[fold] = combined

    supervised_run = evaluate_variant(
        "supervised_projection",
        "all",
        query_ids,
        query_folds,
        matrix,
        study_index,
        label_names,
        fold_values,
        make_embedding_scorer(supervised_by_fold),
        top_k=args.top_k,
    )

    runs = [baseline_run, whitened_run, supervised_run]
    rng = np.random.default_rng(args.seed)
    rows: list[dict[str, object]] = []
    for run in runs:
        rows.extend(summarize_run(run, rng, label_names, rarest, args.n_bootstrap))

    # Paired differences against the centered image baseline.
    paired_rows: list[dict[str, object]] = []
    for method, run in (
        ("whitened_minus_image", whitened_run),
        ("supervised_minus_image", supervised_run),
    ):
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
                run,
                baseline_run,
                label_indices,
                metric,
                rng,
                args.n_bootstrap,
            )
            paired_rows.append(
                {
                    "label": label_group,
                    "method": method,
                    "subset": "all",
                    "n_queries": run.n_queries,
                    "metric": metric_name,
                    "value": value,
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    rows.extend(paired_rows)

    results = pd.DataFrame(rows)
    for column in ("value", "ci_low", "ci_high"):
        results[column] = results[column].round(6)
    args.results_csv.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.results_csv, index=False)

    # ---------------- printed report ----------------
    print(
        f"Images: {len(image_ids)} points, {len(image_study_ids)} studies; "
        f"labels={len(label_names)}; folds={fold_values}; top_k={args.top_k}; "
        f"bootstrap={args.n_bootstrap}; seed={args.seed}"
    )
    print("Rarest 8:", ", ".join(label_names[i] for i in rarest))
    print(
        "Centered-image baseline: same scoring path as run_fusion.image_centered "
        "(per-fold raw-image mean centering, max image score per study)."
    )
    print(
        "No Qdrant store is opened; vectors are read from the existing image "
        "embedding batches and projected in numpy."
    )
    print(
        "PCA: fit on centered non-query-fold study vectors; top 3 components removed; "
        "retained components explain 95% of the post-top-3 variance; whitened then L2-normalized."
    )
    print(
        "Supervised: LogisticRegression(C=1.0, class_weight='balanced', "
        f"max_iter={PROBE_MAX_ITER})."
    )
    print(
        "CANDIDATE CROSS-FIT: every candidate in a non-query fold is scored by a model "
        "trained on the other three non-query folds (inner leave-one-fold-out over the "
        "four non-query folds); query vectors use the model trained on all four. "
        "No in-sample candidate logits are used."
    )
    print()

    print("PCA details per outer fold:")
    print(
        f"{'fold':>4s} {'n_train':>7s} {'n_query':>7s} {'top3_var':>9s} "
        f"{'n_keep':>6s} {'kept/post':>9s} {'kept/total':>10s}"
    )
    for info in pca_info:
        print(
            f"{int(info['fold']):4d} {int(info['n_train']):7d} {int(info['n_query']):7d} "
            f"{float(info['top3_variance']):9.3f} {int(info['n_components']):6d} "
            f"{float(info['kept_variance_post']):9.3f} "
            f"{float(info['kept_variance_total']):10.3f}"
        )
    print(f"Logistic fits that did not converge: {supervised_non_converged}")
    print()

    print("Macro retrieval (95% bootstrap CI over query studies):")
    header = (
        f"{'method':24s} {'subset':6s} {'n_q':>5s} {'group':15s} "
        f"{'P@10':>20s} {'R@10 (hit)':>20s} {'MAP':>20s}"
    )
    print(header)
    for run in runs:
        for group_name in ("macro_all_17", "macro_rarest8"):
            cells = []
            for metric in ("precision@10", "recall@10", "map"):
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
                f"{run.method:24s} {run.subset:6s} {run.n_queries:5d} "
                f"{group_name:15s} " + " ".join(f"{cell:>20s}" for cell in cells)
            )
    print()

    print(
        "Paired difference vs image_centered (95% bootstrap CI over query studies):"
    )
    print(f"{'method':24s} {'group':15s} {'metric':22s} {'delta':>9s}  95% CI")
    for row in paired_rows:
        print(
            f"{row['method']:24s} {row['label']:15s} {row['metric']:22s} "
            f"{row['value']:+9.4f}  [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]"
        )
    print()

    print("Per-label precision@10:")
    print(
        f"{'label':32s} {'n_q':>5s} {'image_centered':>15s} "
        f"{'whitened':>10s} {'supervised':>11s}"
    )
    for label_col, label in enumerate(label_names):
        values = {}
        for method in ("image_centered", "whitened", "supervised_projection"):
            row = results[
                (results["method"] == method)
                & (results["subset"] == "all")
                & (results["label"] == label)
                & (results["metric"] == "precision@10")
            ].iloc[0]
            values[method] = float(row["value"])
        n_queries = int(
            results[
                (results["method"] == "image_centered")
                & (results["subset"] == "all")
                & (results["label"] == label)
                & (results["metric"] == "precision@10")
            ]["n_queries"].iloc[0]
        )
        print(
            f"{label:32s} {n_queries:5d} "
            f"{values['image_centered']:15.4f} "
            f"{values['whitened']:10.4f} "
            f"{values['supervised_projection']:11.4f}"
        )
    print()

    print(
        f"Wrote {args.results_csv} ({len(results)} rows) in "
        f"{time.perf_counter() - started:.1f}s"
    )


if __name__ == "__main__":
    main()
