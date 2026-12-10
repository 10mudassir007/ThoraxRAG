"""Failure analysis for centered-image and supervised-projection retrieval.

Protocol, metrics, centering and supervised projection are identical to
``src/eval/run_projection.py``: leave one study fold out, rank candidate studies,
ignore the query study, require at least one relevant candidate, and use the
same bootstrap/seed conventions.  Everything is computed in numpy from the
existing image embedding batches; no Qdrant store is opened.

Analyses
--------
1. Top-10 failure and composition, per label and system:
   - fraction of label-positive queries whose top-10 holds no relevant study;
   - average top-10 composition over all positive queries and over the failing
     queries: fraction labeled ``normal``, fraction sharing at least one label
     with the query other than the label under evaluation, fraction sharing no
     label with the query at all.
2. Normal dominance: macro P@10 (all 17 and rarest 8) with every ``normal``
   study removed from the candidate set, for both systems.
3. Label-source robustness: ``label_dataframe`` records provenance in
   ``mesh_labels`` / ``text_labels``.  Per-label P@10 is recomputed with
   relevance (and query positivity) restricted to MeSH-derived positives.
4. Twenty randomly sampled rare-label failures (zero relevant in top-10) for the
   supervised system, with the query's labels and its top-3 retrieved studies.

Outputs
-------
``results/failure_analysis.csv`` in a long schema:
``analysis, system, subset, label, n_queries, metric, value, ci_low, ci_high,
query_study_id, query_labels, rank, retrieved_study_id, retrieved_labels,
score``.
"""

from __future__ import annotations

import argparse
import time
import warnings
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
    TOP_K,
    CollectionVectors,
    label_matrix,
    study_image_vectors,
)
from src.eval.run_fusion import load_image_rows
from src.eval.run_projection import build_image_context, supervised_embeddings

DEFAULT_IMAGE_EMB_DIR = Path("data/embeddings")
DEFAULT_VIEWS_CSV = Path("data/processed/image_views.csv")
DEFAULT_FOLDS_CSV = Path("data/processed/folds.csv")
DEFAULT_STUDIES_PARQUET = Path("data/processed/studies.parquet")
DEFAULT_RESULTS_CSV = Path("results/failure_analysis.csv")
N_BOOTSTRAP = 1000
SEED = 42
N_FAILURE_CASES = 20
N_EXAMPLE_RETRIEVED = 3

COLUMNS = [
    "analysis",
    "system",
    "subset",
    "label",
    "n_queries",
    "metric",
    "value",
    "ci_low",
    "ci_high",
    "query_study_id",
    "query_labels",
    "rank",
    "retrieved_study_id",
    "retrieved_labels",
    "score",
]


def mesh_label_matrix(
    labeled: pd.DataFrame, label_names: list[str]
) -> tuple[np.ndarray, dict[str, int]]:
    """Boolean matrix built only from MeSH-derived labels."""
    index = {str(study_id): row for row, study_id in enumerate(labeled["study_id"])}
    matrix = np.zeros((len(labeled), len(label_names)), dtype=bool)
    position = {label: col for col, label in enumerate(label_names)}
    for row, labels in enumerate(labeled["mesh_labels"]):
        for label in labels:
            column = position.get(label)
            if column is not None:
                matrix[row, column] = True
    return matrix, index


def collect_topk(
    scorer, fold_values: list[int], top_k: int
) -> tuple[dict[int, list[str]], dict[int, np.ndarray]]:
    """Return per-query-row top-k study ids and scores for one scorer."""
    top_ids: dict[int, list[str]] = {}
    top_scores: dict[int, np.ndarray] = {}
    for fold in fold_values:
        query_rows, study_ids, study_scores = scorer(fold)
        if query_rows.size == 0:
            continue
        k = min(top_k, len(study_ids))
        order = np.argsort(-study_scores, axis=1, kind="stable")[:, :k]
        for position, row in enumerate(query_rows):
            chosen = order[position]
            top_ids[int(row)] = [str(study_ids[index]) for index in chosen]
            top_scores[int(row)] = np.asarray(study_scores[position, chosen], dtype=np.float64)
    return top_ids, top_scores


def restrict_candidates(scorer, keep_by_study: dict[str, bool]):
    """Wrap a scorer so candidate columns failing ``keep_by_study`` are dropped."""

    def wrapped(fold: int):
        query_rows, study_ids, study_scores = scorer(fold)
        if query_rows.size == 0:
            return query_rows, study_ids, study_scores
        keep = np.array([keep_by_study[str(study_id)] for study_id in study_ids], dtype=bool)
        return query_rows, study_ids[keep], study_scores[:, keep]

    return wrapped


def composition_fractions(
    rows: np.ndarray,
    label_name: str,
    top_ids: dict[int, list[str]],
    query_ids: list[str],
    labels_by_study: dict[str, frozenset[str]],
) -> tuple[float, float, float]:
    """Mean per-query top-10 composition fractions over ``rows``."""
    if rows.size == 0:
        return float("nan"), float("nan"), float("nan")
    normal_values, share_other_values, share_none_values = [], [], []
    for row in rows:
        query_labels = labels_by_study[query_ids[int(row)]]
        other_labels = query_labels - {label_name}
        retrieved = top_ids[int(row)]
        if not retrieved:
            continue
        normal = sum("normal" in labels_by_study[study] for study in retrieved)
        share_other = sum(
            bool(labels_by_study[study] & other_labels) for study in retrieved
        )
        share_none = sum(
            not (labels_by_study[study] & query_labels) for study in retrieved
        )
        denominator = len(retrieved)
        normal_values.append(normal / denominator)
        share_other_values.append(share_other / denominator)
        share_none_values.append(share_none / denominator)
    if not normal_values:
        return float("nan"), float("nan"), float("nan")
    return (
        float(np.mean(normal_values)),
        float(np.mean(share_other_values)),
        float(np.mean(share_none_values)),
    )


def point_value(run, label_index: int, metric: str) -> float:
    """Unbootstrapped per-label metric value."""
    values = {
        "precision@10": run.p10,
        "recall@10": run.hit10,
        "map": run.ap,
    }[metric][run.valid[:, label_index], label_index]
    return float(np.nanmean(values)) if values.size else float("nan")


def summarize_p10(
    run,
    rng: np.random.Generator,
    label_names: list[str],
    rarest: np.ndarray,
    n_bootstrap: int,
    analysis: str,
    system: str,
) -> list[dict[str, object]]:
    """Precision@10 rows only; empty labels yield NaN without warning noise."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        summarized = summarize_run(run, rng, label_names, rarest, n_bootstrap)
    return [
        {
            "analysis": analysis,
            "system": system,
            "subset": "all",
            "label": row["label"],
            "n_queries": row["n_queries"],
            "metric": "precision@10",
            "value": row["value"],
            "ci_low": row["ci_low"],
            "ci_high": row["ci_high"],
        }
        for row in summarized
        if row["metric"] == "precision@10"
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval failure analysis.")
    parser.add_argument("--image-emb-dir", type=Path, default=DEFAULT_IMAGE_EMB_DIR)
    parser.add_argument("--views-csv", type=Path, default=DEFAULT_VIEWS_CSV)
    parser.add_argument("--folds-csv", type=Path, default=DEFAULT_FOLDS_CSV)
    parser.add_argument("--studies-parquet", type=Path, default=DEFAULT_STUDIES_PARQUET)
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_RESULTS_CSV)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-cases", type=int, default=N_FAILURE_CASES)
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
    mesh_matrix, mesh_index = mesh_label_matrix(labeled, label_names)
    if mesh_index != study_index:
        raise RuntimeError("MeSH label matrix index disagrees with the main index")
    prevalence = matrix.sum(axis=0)
    rarest = np.argsort(prevalence, kind="stable")[:8]
    normal_col = label_names.index("normal")

    labels_by_study = {
        str(study_id): frozenset(labels)
        for study_id, labels in zip(labeled["study_id"], labeled["labels"], strict=False)
    }
    studies_with_provenance = int(
        (labeled["mesh_labels"].map(len) + labeled["text_labels"].map(len) > 0).sum()
    )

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

    supervised_by_fold: dict[int, np.ndarray] = {}
    non_converged = 0
    for fold in fold_values:
        centered_study = normalize_rows(
            image_study_vectors.astype(np.float64) - contexts[fold].image_mean
        )
        candidate_rows = np.flatnonzero(image_study_folds != fold)
        query_rows = np.flatnonzero(image_study_folds == fold)
        query_embeddings, candidate_embeddings, fold_non_converged = (
            supervised_embeddings(
                centered_study,
                labels,
                image_study_folds,
                fold,
                fold_values,
                args.seed,
            )
        )
        non_converged += fold_non_converged
        combined = np.zeros((len(image_study_ids), labels.shape[1]), dtype=np.float64)
        combined[query_rows] = query_embeddings
        combined[candidate_rows] = candidate_embeddings
        supervised_by_fold[fold] = combined

    baseline_scorer = make_baseline_scorer()
    supervised_scorer = make_embedding_scorer(supervised_by_fold)
    scorers = {
        "image_centered": baseline_scorer,
        "supervised_projection": supervised_scorer,
    }

    full_runs = {
        system: evaluate_variant(
            system,
            "all",
            query_ids,
            query_folds,
            matrix,
            study_index,
            label_names,
            fold_values,
            scorer,
            top_k=args.top_k,
        )
        for system, scorer in scorers.items()
    }

    rows: list[dict[str, object]] = []

    # ---------------- 1. top-10 failure and composition ----------------
    top_ids_by_system: dict[str, dict[int, list[str]]] = {}
    top_scores_by_system: dict[str, dict[int, np.ndarray]] = {}
    for system, scorer in scorers.items():
        top_ids, top_scores = collect_topk(scorer, fold_values, args.top_k)
        top_ids_by_system[system] = top_ids
        top_scores_by_system[system] = top_scores
        run = full_runs[system]

        for label_col, label in enumerate(label_names):
            positive_rows = np.flatnonzero(run.valid[:, label_col])
            failing = np.array(
                [
                    row
                    for row in positive_rows
                    if not any(
                        matrix[study_index[study_id], label_col]
                        for study_id in top_ids[int(row)]
                    )
                ],
                dtype=np.int64,
            )
            n_positive = int(positive_rows.size)
            n_failing = int(failing.size)
            all_normal, all_other, all_none = composition_fractions(
                positive_rows, label, top_ids, query_ids, labels_by_study
            )
            fail_normal, fail_other, fail_none = composition_fractions(
                failing, label, top_ids, query_ids, labels_by_study
            )
            for metric, value, n_queries in (
                ("zero_relevant_frac", n_failing / n_positive if n_positive else float("nan"), n_positive),
                ("normal_frac_all", all_normal, n_positive),
                ("share_other_frac_all", all_other, n_positive),
                ("share_none_frac_all", all_none, n_positive),
                ("normal_frac_failures", fail_normal, n_failing),
                ("share_other_frac_failures", fail_other, n_failing),
                ("share_none_frac_failures", fail_none, n_failing),
            ):
                rows.append(
                    {
                        "analysis": "top10_composition",
                        "system": system,
                        "subset": "all",
                        "label": label,
                        "n_queries": n_queries,
                        "metric": metric,
                        "value": value,
                    }
                )

    # ---------------- 2. normal removed from the candidate set ----------------
    keep_by_study = {
        str(study_id): not bool(matrix[study_index[str(study_id)], normal_col])
        for study_id in image_study_ids
    }
    restricted_runs = {
        system: evaluate_variant(
            f"{system}_no_normal",
            "all",
            query_ids,
            query_folds,
            matrix,
            study_index,
            label_names,
            fold_values,
            restrict_candidates(scorer, keep_by_study),
            top_k=args.top_k,
        )
        for system, scorer in scorers.items()
    }

    rng = np.random.default_rng(args.seed)
    for system, run in restricted_runs.items():
        rows.extend(
            summarize_p10(
                run, rng, label_names, rarest, args.n_bootstrap, "normal_removed", system
            )
        )

    # ---------------- 3. MeSH-only relevance ----------------
    mesh_runs = {
        system: evaluate_variant(
            f"{system}_mesh",
            "all",
            query_ids,
            query_folds,
            mesh_matrix,
            study_index,
            label_names,
            fold_values,
            scorer,
            top_k=args.top_k,
        )
        for system, scorer in scorers.items()
    }
    for system, run in mesh_runs.items():
        rows.extend(
            summarize_p10(
                run, rng, label_names, rarest, args.n_bootstrap, "mesh_only", system
            )
        )

    # ---------------- 4. sampled rare-label failures ----------------
    supervised_run = full_runs["supervised_projection"]
    supervised_top = top_ids_by_system["supervised_projection"]
    supervised_scores = top_scores_by_system["supervised_projection"]
    failure_pool: list[tuple[int, int]] = []
    for label_col in rarest.tolist():
        for row in np.flatnonzero(supervised_run.valid[:, label_col]):
            if not any(
                matrix[study_index[study_id], label_col]
                for study_id in supervised_top[int(row)]
            ):
                failure_pool.append((int(row), int(label_col)))
    failure_pool.sort(key=lambda pair: (query_ids[pair[0]], label_names[pair[1]]))

    sample_rng = np.random.default_rng(args.seed)
    n_take = min(args.n_cases, len(failure_pool))
    chosen_positions = (
        sample_rng.choice(len(failure_pool), size=n_take, replace=False)
        if n_take
        else np.array([], dtype=np.int64)
    )
    sampled_cases = [failure_pool[int(position)] for position in chosen_positions]

    for row, label_col in sampled_cases:
        retrieved = supervised_top[row][:N_EXAMPLE_RETRIEVED]
        query_study = query_ids[row]
        for rank, study_id in enumerate(retrieved, start=1):
            rows.append(
                {
                    "analysis": "failure_case",
                    "system": "supervised_projection",
                    "subset": "all",
                    "label": label_names[label_col],
                    "n_queries": 1,
                    "metric": "failure_case",
                    "value": float(supervised_scores[row][rank - 1]),
                    "query_study_id": query_study,
                    "query_labels": ";".join(sorted(labels_by_study[query_study])),
                    "rank": rank,
                    "retrieved_study_id": study_id,
                    "retrieved_labels": ";".join(sorted(labels_by_study[study_id])),
                    "score": float(supervised_scores[row][rank - 1]),
                }
            )

    results = pd.DataFrame(rows, columns=COLUMNS)
    for column in ("value", "ci_low", "ci_high", "score"):
        results[column] = pd.to_numeric(results[column], errors="coerce").round(6)
    args.results_csv.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.results_csv, index=False)

    # ---------------- printed report ----------------
    print(
        f"Images: {len(image_ids)} points, {len(image_study_ids)} studies; "
        f"labels={len(label_names)}; top_k={args.top_k}; "
        f"bootstrap={args.n_bootstrap}; seed={args.seed}"
    )
    print("Rarest 8:", ", ".join(label_names[i] for i in rarest))
    print(
        "Systems: image_centered (per-fold raw-image mean centering, max image "
        "score per study) and supervised_projection (17-d cross-fit logits, "
        "same as run_projection)."
    )
    print(
        f"Label provenance IS recorded: mesh_labels and text_labels on {studies_with_provenance} "
        "studies; arm 3 uses MeSH-derived positives for both query positivity and relevance."
    )
    print(
        f"Supervised logistic fits that did not converge: {non_converged}. "
        "Candidate logits are cross-fit (inner leave-one-fold-out); no in-sample candidate logits."
    )
    print(
        "Composition definitions: normal = retrieved carries `normal`; "
        "share_other = retrieved shares >=1 label with the query other than the label under "
        "evaluation; share_none = retrieved shares no label at all with the query."
    )
    print()

    print("=" * 118)
    print("1. Top-10 failure rate and composition per label")
    print("=" * 118)
    table = results[results["analysis"] == "top10_composition"]
    for system in scorers:
        print(f"\nsystem = {system}")
        print(
            f"{'label':32s} {'n_q':>5s} {'fail%':>7s} "
            f"{'norm_all':>9s} {'oth_all':>8s} {'none_all':>9s} "
            f"{'n_fail':>7s} {'norm_f':>8s} {'oth_f':>7s} {'none_f':>8s}"
        )
        block = table[table["system"] == system]
        for label in label_names:
            cells = block[block["label"] == label].set_index("metric")
            n_q = int(cells.loc["zero_relevant_frac", "n_queries"])
            n_fail = int(cells.loc["normal_frac_failures", "n_queries"])
            print(
                f"{label:32s} {n_q:5d} "
                f"{100.0 * float(cells.loc['zero_relevant_frac', 'value']):7.2f} "
                f"{float(cells.loc['normal_frac_all', 'value']):9.4f} "
                f"{float(cells.loc['share_other_frac_all', 'value']):8.4f} "
                f"{float(cells.loc['share_none_frac_all', 'value']):9.4f} "
                f"{n_fail:7d} "
                f"{float(cells.loc['normal_frac_failures', 'value']):8.4f} "
                f"{float(cells.loc['share_other_frac_failures', 'value']):7.4f} "
                f"{float(cells.loc['share_none_frac_failures', 'value']):8.4f}"
            )

    print()
    print("=" * 118)
    print("2. Normal-dominance check: candidates labeled `normal` removed")
    print("=" * 118)
    norm_table = results[results["analysis"] == "normal_removed"]
    print(
        f"{'system':24s} {'group':15s} {'n_q':>5s} {'P@10 (no normal)':>28s} "
        f"{'P@10 (full)':>12s} {'delta':>9s}"
    )
    for system, run in restricted_runs.items():
        full_run = full_runs[system]
        for group, indices in (
            ("macro_all_17", list(range(len(label_names)))),
            ("macro_rarest8", rarest.tolist()),
        ):
            row = norm_table[
                (norm_table["system"] == system)
                & (norm_table["label"] == group)
                & (norm_table["metric"] == "precision@10")
            ].iloc[0]
            full_point = float(
                np.nanmean([point_value(full_run, index, "precision@10") for index in indices])
            )
            print(
                f"{system:24s} {group:15s} {int(row['n_queries']):5d} "
                f"{row['value']:.4f} [{row['ci_low']:.4f},{row['ci_high']:.4f}] "
                f"{full_point:12.4f} {row['value'] - full_point:+9.4f}"
            )
    print(
        "Note: `normal` queries lose their only relevant candidates under this "
        "restriction, so they drop out of the denominator."
    )

    print()
    print("=" * 118)
    print("3. Label-source robustness: MeSH-derived positives only")
    print("=" * 118)
    mesh_table = results[results["analysis"] == "mesh_only"]
    print(
        f"{'label':32s} {'n_mesh_q':>8s} {'image':>9s} {'supervised':>11s} "
        f"{'delta':>9s}"
    )
    for label_col, label in enumerate(label_names):
        cells = {
            system: mesh_table[
                (mesh_table["system"] == system) & (mesh_table["label"] == label)
            ].iloc[0]
            for system in scorers
        }
        n_q = int(cells["supervised_projection"]["n_queries"])
        image_value = float(cells["image_centered"]["value"])
        supervised_value = float(cells["supervised_projection"]["value"])
        if n_q == 0 or not (np.isfinite(image_value) and np.isfinite(supervised_value)):
            print(f"{label:32s} {n_q:8d} {'nan':>9s} {'nan':>11s} {'nan':>9s}")
            continue
        print(
            f"{label:32s} {n_q:8d} {image_value:9.4f} {supervised_value:11.4f} "
            f"{supervised_value - image_value:+9.4f}"
        )
    print(
        "Note: `normal` and `other_abnormal` are fallback/text labels with no MeSH "
        "mapping, so their MeSH-only rows are empty (nan)."
    )

    print()
    print("=" * 118)
    print(f"4. {len(sampled_cases)} sampled rare-label failures (supervised, zero relevant in top-10)")
    print("=" * 118)
    for case_index, (row, label_col) in enumerate(sampled_cases, start=1):
        query_study = query_ids[row]
        print(
            f"\n[{case_index:02d}] label under evaluation: {label_names[label_col]}  "
            f"query: {query_study}  labels: {', '.join(sorted(labels_by_study[query_study]))}"
        )
        for rank, study_id in enumerate(
            supervised_top[row][:N_EXAMPLE_RETRIEVED], start=1
        ):
            print(
                f"     {rank}. {study_id:10s} score={supervised_scores[row][rank - 1]:+.4f}  "
                f"labels: {', '.join(sorted(labels_by_study[study_id])) or '(none)'}"
            )

    print()
    print(
        f"Wrote {args.results_csv} ({len(results)} rows) in "
        f"{time.perf_counter() - started:.1f}s"
    )


if __name__ == "__main__":
    main()
