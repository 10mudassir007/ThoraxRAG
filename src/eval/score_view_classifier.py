"""Create and score a human view-label check for the view classifier.

Default mode samples 100 images from the saved view predictions, 50 predicted
frontal and 50 predicted lateral, and writes ``data/processed/view_check.csv``
with a blank ``true_view`` column for manual filling.

Scoring mode reads the filled file and writes ``results/view_check.csv``:

    uv run python -m src.eval.score_view_classifier --score data/processed/view_check.csv
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

DEFAULT_PREDICTIONS_CSV = Path("data/processed/image_views.csv")
DEFAULT_IMAGES_PARQUET = Path("data/processed/images.parquet")
DEFAULT_OUT_CSV = Path("data/processed/view_check.csv")
DEFAULT_RESULTS_CSV = Path("results/view_check.csv")
DEFAULT_N = 100
DEFAULT_SEED = 42
VALID_VIEWS = ("frontal", "lateral")
Z_95 = 1.959963984540054


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n <= 0:
        raise ValueError("n must be positive")
    p = successes / n
    denominator = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denominator
    half_width = (
        z
        * math.sqrt((p * (1.0 - p) / n) + (z * z) / (4.0 * n * n))
        / denominator
    )
    return max(0.0, center - half_width), min(1.0, center + half_width)


def build_view_check(
    predictions: pd.DataFrame,
    images: pd.DataFrame,
    n: int = DEFAULT_N,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Sample a balanced view-check set with an empty ``true_view`` column."""
    if n <= 0 or n % 2 != 0:
        raise ValueError("n must be a positive even number")
    if "image_id" not in predictions.columns or "view" not in predictions.columns:
        raise ValueError("predictions need image_id and view columns")
    if "image_id" not in images.columns or "file_path" not in images.columns:
        raise ValueError("images table needs image_id and file_path columns")

    merged = predictions[["image_id", "view"]].merge(
        images[["image_id", "file_path"]], on="image_id", how="inner"
    )
    merged = merged.rename(columns={"view": "predicted_view", "file_path": "path"})
    merged["predicted_view"] = (
        merged["predicted_view"].astype(str).str.strip().str.lower()
    )
    merged["path"] = merged["path"].astype(str)
    merged = merged[
        merged["predicted_view"].isin(VALID_VIEWS)
        & merged["path"].notna()
        & (merged["path"].str.strip() != "")
        & (~merged["path"].str.lower().isin({"nan", "none"}))
    ]
    merged = merged.drop_duplicates(subset=["image_id"]).sort_values("image_id")

    per_group = n // 2
    groups = {
        view: merged[merged["predicted_view"] == view]
        for view in VALID_VIEWS
    }
    for view, frame in groups.items():
        if len(frame) < per_group:
            raise ValueError(
                f"not enough predicted-{view} images: {len(frame)} < {per_group}"
            )

    sampled = pd.concat(
        [
            groups[view].sample(
                n=per_group, random_state=seed + offset, replace=False
            )
            for offset, view in enumerate(VALID_VIEWS)
        ],
        ignore_index=True,
    )
    sampled = sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    sampled["true_view"] = ""
    return sampled[["image_id", "path", "predicted_view", "true_view"]]


def _normalise_views(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().str.lower()


def score_view_check(frame: pd.DataFrame) -> tuple[int, int, int, pd.DataFrame]:
    """Return (n_scored, correct, unfilled, confusion matrix)."""
    required = {"predicted_view", "true_view"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    predicted = _normalise_views(frame["predicted_view"])
    true = _normalise_views(frame["true_view"])

    invalid = sorted(
        (set(predicted) | set(true)) - set(VALID_VIEWS) - {""}
    )
    if invalid:
        raise ValueError(
            "true_view and predicted_view must be frontal, lateral, or blank; "
            f"found {invalid}"
        )

    filled = true.isin(VALID_VIEWS)
    unfilled = int((~filled).sum())
    scored = frame[filled]
    if scored.empty:
        raise ValueError(
            "no filled true_view rows; fill the true_view column before --score"
        )

    true_filled = _normalise_views(scored["true_view"])
    predicted_filled = _normalise_views(scored["predicted_view"])
    if not predicted_filled.isin(VALID_VIEWS).all():
        raise ValueError("filled rows need a predicted_view of frontal or lateral")
    n = len(scored)
    correct = int((true_filled == predicted_filled).sum())
    matrix = pd.crosstab(true_filled, predicted_filled).reindex(
        index=list(VALID_VIEWS), columns=list(VALID_VIEWS), fill_value=0
    )
    return n, correct, unfilled, matrix


def print_score(n: int, correct: int, unfilled: int, matrix: pd.DataFrame) -> tuple[float, float, float]:
    """Print accuracy, Wilson CI, and confusion matrix; return the values."""
    accuracy = correct / n
    low, high = wilson_interval(correct, n)
    print(f"Scored rows: {n} (blank/unscored: {unfilled})")
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"95% Wilson CI: [{low:.4f}, {high:.4f}] "
          f"([{low * 100:.2f}%, {high * 100:.2f}%])")
    print("Confusion matrix (rows=true, columns=predicted):")
    print(matrix.to_string())
    return accuracy, low, high


def write_results(
    path: Path,
    n: int,
    correct: int,
    accuracy: float,
    low: float,
    high: float,
    unfilled: int,
    matrix: pd.DataFrame,
) -> None:
    """Write a one-row summary in the project's results directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(
        [
            {
                "n": n,
                "correct": correct,
                "accuracy": accuracy,
                "ci_low": low,
                "ci_high": high,
                "unfilled": unfilled,
                "true_frontal_pred_frontal": int(matrix.loc["frontal", "frontal"]),
                "true_frontal_pred_lateral": int(matrix.loc["frontal", "lateral"]),
                "true_lateral_pred_frontal": int(matrix.loc["lateral", "frontal"]),
                "true_lateral_pred_lateral": int(matrix.loc["lateral", "lateral"]),
            }
        ]
    )
    summary.to_csv(path, index=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Sample a balanced view-check set, or score a filled view_check.csv. "
            "The true_view column is intentionally left blank when sampling."
        )
    )
    parser.add_argument(
        "--score",
        type=Path,
        metavar="CSV",
        help="score a filled view_check.csv instead of sampling a new one",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=DEFAULT_PREDICTIONS_CSV,
        help=f"view predictions CSV (default: {DEFAULT_PREDICTIONS_CSV})",
    )
    parser.add_argument(
        "--images-parquet",
        type=Path,
        default=DEFAULT_IMAGES_PARQUET,
        help=f"image table with file_path (default: {DEFAULT_IMAGES_PARQUET})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_CSV,
        help=f"sampled checklist output (default: {DEFAULT_OUT_CSV})",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS_CSV,
        help=f"scored summary output (default: {DEFAULT_RESULTS_CSV})",
    )
    parser.add_argument("--n", type=int, default=DEFAULT_N, help="total sample size")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="sampling seed")
    args = parser.parse_args(argv)

    if args.score is not None:
        try:
            frame = pd.read_csv(args.score, keep_default_na=False)
            n, correct, unfilled, matrix = score_view_check(frame)
            accuracy, low, high = print_score(n, correct, unfilled, matrix)
            write_results(
                args.results, n, correct, accuracy, low, high, unfilled, matrix
            )
        except (ValueError, OSError) as exc:
            print(f"error: {exc}")
            return 1
        print(f"Wrote {args.results}")
        return 0

    try:
        predictions = pd.read_csv(args.predictions)
        images = pd.read_parquet(args.images_parquet)
        sampled = build_view_check(predictions, images, n=args.n, seed=args.seed)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}")
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sampled.to_csv(args.out, index=False)
    counts = sampled["predicted_view"].value_counts().to_dict()
    print(f"Wrote {len(sampled)} rows to {args.out}")
    print(f"Predicted view counts: {counts}")
    print("true_view is blank; fill it with frontal or lateral before scoring.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
