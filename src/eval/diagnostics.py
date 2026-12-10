"""Diagnostics for the image-only retrieval baseline.

The retrieval protocol is identical to ``src/eval/run_baselines.py``: leave one
study fold out, rank candidate studies by the max image score, ignore the query
study, score only queries positive for a label, and report precision@10,
recall@10 (hit) and average precision with study-level bootstrap CIs.

Variants
--------
1. mean_centered: per fold, subtract the mean raw image embedding of the
   candidate folds from both the corpus images and the (F+L) study vector,
   L2-renormalize, then rank as usual.
2. view_matched: no study-mean vector. The study's frontal vector searches only
   frontal images, the lateral vector only lateral images, and the two
   study-level max scores are summed (a missing view contributes nothing).
3. mean_centered_view_matched: variant 1's centering applied inside variant 2.
4. linear_probe: per label, logistic regression (class_weight="balanced") on the
   original study vector, trained on four folds and scored on the held-out fold;
   ROC-AUC is computed on the pooled out-of-fold scores, with a study-level
   bootstrap CI, plus macro over all 17 labels and over the 8 rarest.
5. chance: expected precision@10 from label prevalence for the rarest 8, using
   the same candidate sets as the image-only baseline.

Variants 1 and 4 reuse ``run_baselines.study_image_vectors`` exactly, so their
delta against the baseline isolates centering / probing rather than a change of
study vector; variants 2 and 3 use the normalized per-view mean as the query.

Reads only existing artifacts; writes ``results/diagnostics.csv``.
"""

from __future__ import annotations

import argparse
import os
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient
from scipy.stats import rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from src.data.labeler import label_dataframe
from src.eval.run_baselines import (
    METRICS,
    TOP_K,
    RunResult,
    bootstrap_mean_ci,
    label_matrix,
    load_points,
    macro_bootstrap_cis,
    per_label_values,
    study_image_vectors,
)

DEFAULT_FOLDS_CSV = Path("data/processed/folds.csv")
DEFAULT_STUDIES_PARQUET = Path("data/processed/studies.parquet")
DEFAULT_BASELINES_CSV = Path("results/baselines.csv")
DEFAULT_RESULTS_CSV = Path("results/diagnostics.csv")
DEFAULT_LOCAL_PATH = Path("data/qdrant_local")
N_BOOTSTRAP = 1000
SEED = 42
PROBE_MAX_ITER = 2000

FoldScores = Callable[[int], tuple[np.ndarray, np.ndarray, np.ndarray]]


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize each row, leaving zero rows at zero."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def study_view_vectors(
    images,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return study ids plus per-view mean vectors (frontal, lateral) and masks."""
    unit = normalize_rows(images.vectors.astype(np.float64))
    studies, codes = np.unique(images.study_ids, return_inverse=True)
    bucket = (images.views == "lateral").astype(np.int8)
    n_studies, dim = len(studies), unit.shape[1]

    accum = np.zeros((n_studies, 2, dim), dtype=np.float64)
    counts = np.zeros((n_studies, 2), dtype=np.float64)
    np.add.at(accum, (codes, bucket), unit)
    np.add.at(counts, (codes, bucket), 1.0)

    means = accum / np.maximum(counts, 1.0)[:, :, None]
    means = normalize_rows(means.reshape(-1, dim)).reshape(n_studies, 2, dim)
    present = counts > 0
    means[~present] = 0.0
    return studies, means[:, 0], means[:, 1], present[:, 0], present[:, 1]


def group_max(scores: np.ndarray, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Max-reduce score columns by study code, returning (scores, group codes)."""
    order = np.argsort(codes, kind="stable")
    sorted_codes = codes[order]
    starts = np.flatnonzero(np.r_[True, sorted_codes[1:] != sorted_codes[:-1]])
    return np.maximum.reduceat(scores[:, order], starts, axis=1), sorted_codes[starts]


def evaluate_variant(
    method: str,
    subset: str,
    query_ids: list[str],
    query_folds: np.ndarray,
    matrix: np.ndarray,
    study_index: dict[str, int],
    label_names: list[str],
    fold_values: list[int],
    fold_scorer: FoldScores,
    top_k: int = TOP_K,
) -> RunResult:
    """Collect per-query metrics using a fold-specific scoring callback."""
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
        query_rows, study_ids, study_scores = fold_scorer(fold)
        if query_rows.size == 0:
            continue
        n_studies = len(study_ids)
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


def auc_score(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based ROC-AUC that handles ties."""
    positives = int(y_true.sum())
    negatives = len(y_true) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float(
        (ranks[y_true].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    )


def fit_probe_scores(
    features: np.ndarray,
    labels: np.ndarray,
    folds: np.ndarray,
    fold_values: list[int],
    seed: int,
) -> tuple[np.ndarray, int]:
    """Cross-fit one logistic regression per label; returns out-of-fold scores."""
    scores = np.full(labels.shape, np.nan, dtype=np.float64)
    non_converged = 0
    for fold in fold_values:
        train = folds != fold
        test = folds == fold
        for label_col in range(labels.shape[1]):
            target = labels[:, label_col]
            model = LogisticRegression(
                class_weight="balanced",
                max_iter=PROBE_MAX_ITER,
                random_state=seed,
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(features[train], target[train])
            non_converged += sum(
                1 for warning in caught if issubclass(warning.category, ConvergenceWarning)
            )
            scores[test, label_col] = model.predict_proba(features[test])[:, 1]
    return scores, non_converged


def bootstrap_auc(
    labels: np.ndarray,
    scores: np.ndarray,
    rng: np.random.Generator,
    n_bootstrap: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-label AUC plus a (n_bootstrap, n_labels) table of resampled AUCs."""
    n_studies, n_labels = labels.shape
    per_label = np.array(
        [auc_score(labels[:, i], scores[:, i]) for i in range(n_labels)]
    )
    draws = rng.integers(0, n_studies, size=(n_bootstrap, n_studies))
    boot = np.full((n_bootstrap, n_labels), np.nan, dtype=np.float64)
    for row, sampled in enumerate(draws):
        draw_labels = labels[sampled]
        draw_scores = scores[sampled]
        for label_col in range(n_labels):
            boot[row, label_col] = auc_score(
                draw_labels[:, label_col], draw_scores[:, label_col]
            )
    return per_label, boot


def chance_precision(
    label_col: int,
    matrix: np.ndarray,
    folds: np.ndarray,
    query_rows: np.ndarray,
    fold_values: list[int],
) -> tuple[float, int]:
    """Prevalence-based expected P@10 over query studies positive for a label."""
    weighted = 0.0
    total_queries = 0
    for fold in fold_values:
        candidate_rows = np.flatnonzero(folds != fold)
        n_relevant = int(matrix[candidate_rows, label_col].sum())
        selected = query_rows[(folds[query_rows] == fold) & matrix[query_rows, label_col]]
        if selected.size == 0:
            continue
        weighted += selected.size * (n_relevant / candidate_rows.size)
        total_queries += selected.size
    if total_queries == 0:
        return float("nan"), 0
    return weighted / total_queries, total_queries


def summarize_run(
    run: RunResult,
    rng: np.random.Generator,
    label_names: list[str],
    rarest: np.ndarray,
    n_bootstrap: int,
) -> list[dict[str, object]]:
    """Per-label and macro metric rows with bootstrap CIs."""
    rows: list[dict[str, object]] = []
    for label_index, label in enumerate(label_names):
        for metric in METRICS:
            values = per_label_values(run, label_index, metric)
            low, high = bootstrap_mean_ci(values, rng, n_bootstrap)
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
        cis = macro_bootstrap_cis(run, label_indices, rng, n_bootstrap)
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
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Image retrieval diagnostics.")
    parser.add_argument("--qdrant-path", type=Path, default=None)
    parser.add_argument("--folds-csv", type=Path, default=DEFAULT_FOLDS_CSV)
    parser.add_argument("--studies-parquet", type=Path, default=DEFAULT_STUDIES_PARQUET)
    parser.add_argument("--baselines-csv", type=Path, default=DEFAULT_BASELINES_CSV)
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_RESULTS_CSV)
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
    finally:
        client.close()

    folds = pd.read_csv(args.folds_csv)
    fold_by_study = dict(
        zip(folds["study_id"].astype(str), folds["fold"].astype(int), strict=False)
    )
    studies = pd.read_parquet(args.studies_parquet)
    labeled = label_dataframe(studies)
    label_names = sorted({label for labels in labeled["labels"] for label in labels})
    matrix, study_index = label_matrix(labeled, label_names)
    fold_values = sorted({int(fold) for fold in fold_by_study.values()})

    study_ids, frontal, lateral, has_frontal, has_lateral = study_view_vectors(images)
    # Variants 1 and the probe use the exact study vector from run_baselines;
    # variant 2/3 queries use the normalized per-view mean instead.
    reference_ids, combined = study_image_vectors(images)
    if list(study_ids) != reference_ids:
        raise RuntimeError("per-view helper disagrees with study_image_vectors()")

    query_folds = np.array(
        [fold_by_study[study_id] for study_id in study_ids], dtype=np.int16
    )
    query_rows = np.arange(len(study_ids))
    row_study_ids = images.study_ids
    row_folds = images.folds
    row_bucket = (images.views == "lateral").astype(np.int8)
    query_views = np.stack([frontal, lateral], axis=1)
    dim = images.vectors.shape[1]

    def centered_scorer(fold: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q_rows = np.flatnonzero(query_folds == fold)
        c_rows = np.flatnonzero(row_folds != fold)
        mean = images.vectors[c_rows].astype(np.float64).mean(axis=0)
        corpus = normalize_rows(images.vectors[c_rows].astype(np.float64) - mean)
        queries = normalize_rows(combined[q_rows].astype(np.float64) - mean)
        codes, corpus_ids = pd.factorize(row_study_ids[c_rows])
        scores, group_codes = group_max(queries @ corpus.T, codes)
        return q_rows, np.asarray(corpus_ids)[group_codes], scores

    def view_matched_scorer(fold: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q_rows = np.flatnonzero(query_folds == fold)
        c_rows = np.flatnonzero(row_folds != fold)
        codes, corpus_ids = pd.factorize(row_study_ids[c_rows])
        scores = np.zeros((q_rows.size, len(corpus_ids)), dtype=np.float64)
        for view in (0, 1):
            view_rows = row_bucket[c_rows] == view
            if not view_rows.any():
                continue
            queries = query_views[q_rows, view]
            if not np.any(queries):
                continue
            raw = queries @ images.vectors[c_rows[view_rows]].T
            maxed, group_codes = group_max(raw, codes[view_rows])
            scores[:, group_codes] += maxed
        return q_rows, np.asarray(corpus_ids), scores

    def centered_view_matched_scorer(
        fold: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q_rows = np.flatnonzero(query_folds == fold)
        c_rows = np.flatnonzero(row_folds != fold)
        mean = images.vectors[c_rows].astype(np.float64).mean(axis=0)
        corpus_unit = normalize_rows(images.vectors.astype(np.float64) - mean)
        flat = normalize_rows(query_views[q_rows].reshape(-1, dim) - mean)
        flat = flat.reshape(q_rows.size, 2, dim)
        flat[:, 0][~has_frontal[q_rows]] = 0.0
        flat[:, 1][~has_lateral[q_rows]] = 0.0

        codes, corpus_ids = pd.factorize(row_study_ids[c_rows])
        scores = np.zeros((q_rows.size, len(corpus_ids)), dtype=np.float64)
        for view in (0, 1):
            view_rows = row_bucket[c_rows] == view
            if not view_rows.any():
                continue
            queries = flat[:, view]
            if not np.any(queries):
                continue
            raw = queries @ corpus_unit[c_rows[view_rows]].T
            maxed, group_codes = group_max(raw, codes[view_rows])
            scores[:, group_codes] += maxed
        return q_rows, np.asarray(corpus_ids), scores

    rng = np.random.default_rng(args.seed)
    prevalence = matrix.sum(axis=0)
    rarest = np.argsort(prevalence, kind="stable")[:8]

    variant_specs = (
        ("image_mean_centered", centered_scorer),
        ("image_view_matched", view_matched_scorer),
        ("image_mean_centered_view_matched", centered_view_matched_scorer),
    )
    runs = [
        evaluate_variant(
            method,
            "all",
            list(study_ids),
            query_folds,
            matrix,
            study_index,
            label_names,
            fold_values,
            scorer,
            top_k=args.top_k,
        )
        for method, scorer in variant_specs
    ]

    rows: list[dict[str, object]] = []
    for run in runs:
        rows.extend(summarize_run(run, rng, label_names, rarest, args.n_bootstrap))

    # Linear probe on the original study vectors.
    probe_features = combined.astype(np.float64)
    probe_labels = matrix[[study_index[str(study_id)] for study_id in study_ids]]
    probe_scores, non_converged = fit_probe_scores(
        probe_features, probe_labels, query_folds, fold_values, args.seed
    )
    per_label_auc, auc_boot = bootstrap_auc(
        probe_labels, probe_scores, rng, args.n_bootstrap
    )
    macro_all_draws = np.nanmean(auc_boot, axis=1)
    macro_rarest_draws = np.nanmean(auc_boot[:, rarest], axis=1)

    for label_col, label in enumerate(label_names):
        low, high = np.percentile(auc_boot[:, label_col], [2.5, 97.5])
        rows.append(
            {
                "label": label,
                "method": "linear_probe",
                "subset": "all",
                "n_queries": int(probe_labels.shape[0]),
                "metric": "roc_auc",
                "value": float(per_label_auc[label_col]),
                "ci_low": float(low),
                "ci_high": float(high),
            }
        )

    for group_name, draws, mask in (
        ("macro_all_17", macro_all_draws, np.ones(len(label_names), dtype=bool)),
        (
            "macro_rarest8",
            macro_rarest_draws,
            np.isin(np.arange(len(label_names)), rarest),
        ),
    ):
        low, high = np.percentile(draws, [2.5, 97.5])
        rows.append(
            {
                "label": group_name,
                "method": "linear_probe",
                "subset": "all",
                "n_queries": int(probe_labels.shape[0]),
                "metric": "roc_auc",
                "value": float(np.nanmean(per_label_auc[mask])),
                "ci_low": float(low),
                "ci_high": float(high),
            }
        )

    # Chance precision@10 for the rarest 8.
    chance_rows: dict[str, tuple[float, int]] = {}
    for label_col in rarest:
        value, n_queries = chance_precision(
            label_col, matrix, query_folds, query_rows, fold_values
        )
        chance_rows[label_names[label_col]] = (value, n_queries)
        rows.append(
            {
                "label": label_names[label_col],
                "method": "chance",
                "subset": "all",
                "n_queries": n_queries,
                "metric": "precision@10",
                "value": value,
                "ci_low": float("nan"),
                "ci_high": float("nan"),
            }
        )

    results = pd.DataFrame(rows)
    for column in ("value", "ci_low", "ci_high"):
        results[column] = results[column].round(6)
    args.results_csv.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.results_csv, index=False)

    baselines = pd.read_csv(args.baselines_csv)
    base_macro = baselines[
        (baselines["method"] == "image")
        & (baselines["subset"] == "all")
        & (baselines["label"].isin(["macro_all_17", "macro_rarest8"]))
    ]

    print("Qdrant store:", local_path.resolve())
    print(
        f"images={len(images.study_ids)} (studies={len(study_ids)}); "
        f"labels={len(label_names)}; folds={fold_values}; top_k={args.top_k}; "
        f"bootstrap={args.n_bootstrap}; seed={args.seed}"
    )
    print("Rarest 8:", ", ".join(label_names[i] for i in rarest))
    print()

    def format_cells(frame: pd.DataFrame, method: str, group: str) -> str:
        cells = []
        for metric in METRICS:
            row = frame[
                (frame["method"] == method)
                & (frame["label"] == group)
                & (frame["metric"] == metric)
            ].iloc[0]
            cells.append(
                f"{row['value']:.4f} [{row['ci_low']:.4f},{row['ci_high']:.4f}]"
            )
        return " ".join(f"{cell:>22s}" for cell in cells)

    print("Macro retrieval (image-only, subset=all, 95% bootstrap CI):")
    print(
        f"{'method':34s} {'group':15s} {'n_q':>5s} "
        f"{'P@10':>22s} {'R@10':>22s} {'MAP':>22s}"
    )
    for group_name in ("macro_all_17", "macro_rarest8"):
        n_queries = int(
            base_macro[
                (base_macro["method"] == "image") & (base_macro["label"] == group_name)
            ]["n_queries"].iloc[0]
        )
        print(
            f"{'image (baseline)':34s} {group_name:15s} {n_queries:5d} "
            + format_cells(base_macro, "image", group_name)
        )
    for run in runs:
        for group_name in ("macro_all_17", "macro_rarest8"):
            print(
                f"{run.method:34s} {group_name:15s} {run.n_queries:5d} "
                + format_cells(results, run.method, group_name)
            )

    print()
    print(
        "Linear probe ROC-AUC (logistic regression, class_weight=balanced, "
        f"5-fold cross-fit; non-converged fits: {non_converged}):"
    )
    print(f"{'label':32s} {'n_pos':>6s} {'AUC':>8s}  95% CI")
    for label_col, label in enumerate(label_names):
        low, high = np.percentile(auc_boot[:, label_col], [2.5, 97.5])
        print(
            f"{label:32s} {int(probe_labels[:, label_col].sum()):6d} "
            f"{per_label_auc[label_col]:8.4f}  [{low:.4f}, {high:.4f}]"
        )
    for group_name, draws, mask in (
        ("macro_all_17", macro_all_draws, np.ones(len(label_names), dtype=bool)),
        (
            "macro_rarest8",
            macro_rarest_draws,
            np.isin(np.arange(len(label_names)), rarest),
        ),
    ):
        low, high = np.percentile(draws, [2.5, 97.5])
        print(
            f"{group_name:32s} {'':6s} {np.nanmean(per_label_auc[mask]):8.4f}  "
            f"[{low:.4f}, {high:.4f}]"
        )

    print()
    print("Chance precision@10, rarest 8 (prevalence among candidate studies):")
    image_p10 = baselines[
        (baselines["method"] == "image")
        & (baselines["subset"] == "all")
        & (baselines["metric"] == "precision@10")
    ].set_index("label")
    print(f"{'label':32s} {'n_pos':>6s} {'prev':>7s} {'chance':>8s} {'image P@10':>11s}")
    for label_col in rarest:
        label = label_names[label_col]
        value, _ = chance_rows[label]
        print(
            f"{label:32s} {int(prevalence[label_col]):6d} "
            f"{prevalence[label_col] / len(studies):7.3f} {value:8.4f} "
            f"{float(image_p10.loc[label, 'value']):11.4f}"
        )

    print()
    print(
        f"Wrote {args.results_csv} ({len(results)} rows) in "
        f"{time.perf_counter() - started:.1f}s"
    )


if __name__ == "__main__":
    main()
