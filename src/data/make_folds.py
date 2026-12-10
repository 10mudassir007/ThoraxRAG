"""Assign studies to 5 folds with greedy multilabel stratification.

Labels come from the same negation-aware labeler used elsewhere in the pipeline.
Labels are processed from rarest to most common; for each label, every unassigned
study carrying it goes to the fold with the fewest positives of that label at that
moment (ties broken by fewest total studies, then lowest fold index). Within a
label, studies are visited in a seeded random order so the result is reproducible.

Folds are defined per study, so every image row inherits its study's fold by
joining on study_id.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.labeler import label_dataframe

DEFAULT_STUDIES_PARQUET = Path("data/processed/studies.parquet")
DEFAULT_FOLDS_CSV = Path("data/processed/folds.csv")
DEFAULT_N_FOLDS = 5
DEFAULT_SEED = 42
DEFAULT_SAMPLE_SIZE = 10


def assign_folds(
    labels_per_study: list[list[str]],
    n_folds: int = DEFAULT_N_FOLDS,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Return one 0-based fold index per study using greedy multilabel stratification."""
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")

    n_studies = len(labels_per_study)
    fold = np.full(n_studies, -1, dtype=int)
    label_totals = Counter(label for labels in labels_per_study for label in labels)
    positives = {label: np.zeros(n_folds, dtype=int) for label in label_totals}
    fold_sizes = np.zeros(n_folds, dtype=int)

    order = np.random.default_rng(seed).permutation(n_studies)

    def best_fold(label: str) -> int:
        counts = positives[label]
        candidates = np.flatnonzero(counts == counts.min())
        if len(candidates) > 1:
            sizes = fold_sizes[candidates]
            candidates = candidates[sizes == sizes.min()]
        return int(candidates[0])

    def place(study_idx: int, fold_idx: int) -> None:
        fold[study_idx] = fold_idx
        fold_sizes[fold_idx] += 1
        for label in labels_per_study[study_idx]:
            positives[label][fold_idx] += 1

    for label in sorted(label_totals, key=lambda name: label_totals[name]):
        for study_idx in order:
            if fold[study_idx] != -1 or label not in labels_per_study[study_idx]:
                continue
            place(int(study_idx), best_fold(label))

    for study_idx in range(n_studies):
        if fold[study_idx] == -1:
            place(study_idx, int(np.argmin(fold_sizes)))

    return fold


def label_fold_table(
    labels_per_study: list[list[str]],
    fold: np.ndarray,
    n_folds: int = DEFAULT_N_FOLDS,
) -> pd.DataFrame:
    """Build a labels × folds matrix of positive counts, ordered by prevalence."""
    labels = sorted({label for tags in labels_per_study for label in tags})
    label_index = {label: i for i, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels_per_study)), dtype=np.int16)
    for study_idx, tags in enumerate(labels_per_study):
        for label in tags:
            matrix[label_index[label], study_idx] = 1

    table = pd.DataFrame(
        {f"fold_{f}": matrix[:, fold == f].sum(axis=1) for f in range(n_folds)},
        index=pd.Index(labels, name="label"),
    )
    table["total"] = matrix.sum(axis=1)
    return table.sort_values("total", ascending=False)


def indication_summary(studies: pd.DataFrame) -> dict[str, object]:
    """Count empty/missing indications and describe the non-empty ones."""
    indications = studies["indication"].fillna("").astype(str).str.strip()
    empty_mask = indications == ""
    non_empty = indications[~empty_mask]
    return {
        "total": len(studies),
        "empty_or_missing": int(empty_mask.sum()),
        "non_empty": int(len(non_empty)),
        "median_words": float(non_empty.str.split().str.len().median()),
    }


def sample_indications(
    studies: pd.DataFrame,
    n: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Return n randomly chosen non-empty indications with their study IDs."""
    indications = studies["indication"].fillna("").astype(str).str.strip()
    candidates = studies.loc[indications != "", ["study_id"]].copy()
    candidates["indication"] = indications[indications != ""]
    take = min(n, len(candidates))
    chosen = candidates.sample(n=take, random_state=seed).reset_index(drop=True)
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Assign studies to folds with greedy multilabel stratification."
    )
    parser.add_argument("--studies-parquet", type=Path, default=DEFAULT_STUDIES_PARQUET)
    parser.add_argument("--folds-csv", type=Path, default=DEFAULT_FOLDS_CSV)
    parser.add_argument("--n-folds", type=int, default=DEFAULT_N_FOLDS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    args = parser.parse_args()

    studies = pd.read_parquet(args.studies_parquet)
    labeled = label_dataframe(studies)
    labels_per_study = [list(labels) for labels in labeled["labels"]]

    fold = assign_folds(labels_per_study, n_folds=args.n_folds, seed=args.seed)
    folds = pd.DataFrame({"study_id": studies["study_id"].astype(str), "fold": fold})

    args.folds_csv.parent.mkdir(parents=True, exist_ok=True)
    folds.to_csv(args.folds_csv, index=False)

    print(f"Wrote {len(folds)} study fold assignments to {args.folds_csv}")
    print()
    print("Studies per fold:")
    sizes = folds["fold"].value_counts().sort_index()
    for fold_idx, count in sizes.items():
        print(f"  fold {fold_idx}: {count}")

    duplicates = int(folds["study_id"].duplicated().sum())
    covered = set(folds["study_id"]) == set(studies["study_id"].astype(str))
    print()
    print(f"Studies in more than one fold: {duplicates}")
    print(f"Every study assigned exactly once: {covered and duplicates == 0}")

    print()
    print("Positives per fold by label:")
    table = label_fold_table(labels_per_study, fold, n_folds=args.n_folds)
    print(table.to_string())

    stats = indication_summary(studies)
    print()
    print(f"Total studies: {stats['total']}")
    print(f"Empty or missing indication: {stats['empty_or_missing']}")
    print(
        f"Median words in non-empty indications: {stats['median_words']:.1f} "
        f"(n={stats['non_empty']})"
    )
    print()
    print(f"{args.sample_size} random non-empty indications:")
    sample = sample_indications(studies, n=args.sample_size, seed=args.seed)
    print(sample.to_string(index=False, max_colwidth=None))


if __name__ == "__main__":
    main()
