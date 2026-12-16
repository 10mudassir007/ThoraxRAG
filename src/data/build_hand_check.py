"""Build the 51-row stratified hand_check.csv sample (3 studies per label across 17 labels)."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

from src.data.labeler import MANUAL_STUDY_OVERRIDES, label_dataframe

DEFAULT_STUDIES_PATH = Path("data/processed/studies.parquet")
DEFAULT_OUT_PATH = Path("data/processed/hand_check.csv")
DEFAULT_SEED = 42

TRACKED_FINDINGS: tuple[str, ...] = (
    "degenerative_spine",
    "calcified_granuloma",
    "opacity_consolidation",
    "cardiomegaly",
    "medical_device",
    "atelectasis",
    "hypoinflation",
    "hyperinflation_emphysema",
    "tortuous_aorta",
    "vascular_calcification",
    "scarring_fibrosis",
    "pleural_effusion_or_blunting",
    "nodule_mass",
    "edema_congestion",
    "interstitial_opacity",
)

COLUMNS: list[str] = [
    "study_id",
    "label",
    "source",
    "hedged",
    "findings",
    "impression",
    "correct",
    "note",
]


def _pick_one(
    pool: list[pd.Series],
    used_ids: set[str],
    rng: random.Random,
) -> pd.Series:
    """Sample one row from pool, preferring study_ids not yet chosen."""
    unused = [r for r in pool if r["study_id"] not in used_ids]
    candidates = unused if unused else pool
    if not candidates:
        raise ValueError("Cannot sample from an empty pool")
    chosen = rng.choice(candidates)
    used_ids.add(chosen["study_id"])
    return chosen


def _pick_many(
    pool: list[pd.Series],
    k: int,
    used_ids: set[str],
    rng: random.Random,
    exclude_ids: set[str] | None = None,
) -> list[pd.Series]:
    """Sample up to k distinct rows from pool, preferring globally unused study_ids."""
    excluded = set(exclude_ids or ())
    picked: list[pd.Series] = []
    for _ in range(k):
        avail = [r for r in pool if r["study_id"] not in excluded]
        if not avail:
            break
        row = _pick_one(avail, used_ids, rng)
        excluded.add(row["study_id"])
        picked.append(row)
    return picked


def _normal_source(row: pd.Series) -> str:
    sid = row["study_id"]
    if sid in MANUAL_STUDY_OVERRIDES:
        return "override"
    return "mesh" if list(row["mesh_tags"]) == ["normal"] else "text"


def _make_row(row: pd.Series, label: str, source: str) -> dict[str, str]:
    hedged = "y" if label in set(row["hedged_findings"]) else "n"
    return {
        "study_id": str(row["study_id"]),
        "label": label,
        "source": source,
        "hedged": hedged,
        "findings": str(row["findings"]),
        "impression": str(row["impression"]),
        "correct": "",
        "note": "",
    }


def build_hand_check(
    studies_df: pd.DataFrame,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Sample 51 rows (3 per label across 15 findings, normal, other_abnormal)."""
    rng = random.Random(seed)  # noqa: S311 - deterministic sampling, not security
    labeled = label_dataframe(studies_df)
    rows_list = [r for _, r in labeled.iterrows()]
    used_ids: set[str] = set()
    output_rows: list[dict[str, str]] = []

    for finding in TRACKED_FINDINGS:
        ta_hedged = [
            r
            for r in rows_list
            if finding in r["text_labels"]
            and finding not in r["mesh_labels"]
            and finding in r["hedged_findings"]
        ]
        ta_unhedged = [
            r
            for r in rows_list
            if finding in r["text_labels"]
            and finding not in r["mesh_labels"]
            and finding not in r["hedged_findings"]
        ]
        mesh_pool = [r for r in rows_list if finding in r["mesh_labels"]]

        picked_ta: list[pd.Series] = []
        picked_ids: set[str] = set()

        # 1 hedged text-added if any exist
        if ta_hedged:
            h_row = _pick_one(ta_hedged, used_ids, rng)
            picked_ta.append(h_row)
            picked_ids.add(h_row["study_id"])

        # Fill up to 2 text-added from unhedged (or remaining hedged if unhedged exhausted)
        need_ta = 2 - len(picked_ta)
        more_unhedged = _pick_many(ta_unhedged, need_ta, used_ids, rng, exclude_ids=picked_ids)
        picked_ta.extend(more_unhedged)
        picked_ids.update(r["study_id"] for r in more_unhedged)

        if len(picked_ta) < 2:
            more_hedged = _pick_many(
                ta_hedged, 2 - len(picked_ta), used_ids, rng, exclude_ids=picked_ids
            )
            picked_ta.extend(more_hedged)
            picked_ids.update(r["study_id"] for r in more_hedged)

        # 1 MeSH (or more if fewer than 2 text-added exist)
        need_mesh = 3 - len(picked_ta)
        picked_mesh = _pick_many(mesh_pool, need_mesh, used_ids, rng, exclude_ids=picked_ids)

        for r in picked_ta:
            output_rows.append(_make_row(r, finding, "text"))
        for r in picked_mesh:
            output_rows.append(_make_row(r, finding, "mesh"))

    # normal: 1 MeSH, 1 No Indexing, 1 any
    normal_rows = [r for r in rows_list if list(r["labels"]) == ["normal"]]
    normal_mesh = [r for r in normal_rows if list(r["mesh_tags"]) == ["normal"]]
    normal_no_idx = [r for r in normal_rows if len(r["mesh_tags"]) == 0]

    n1 = _pick_one(normal_mesh, used_ids, rng)
    n2 = _pick_one([r for r in normal_no_idx if r["study_id"] != n1["study_id"]], used_ids, rng)
    n3 = _pick_one(
        [r for r in normal_rows if r["study_id"] not in {n1["study_id"], n2["study_id"]}],
        used_ids,
        rng,
    )
    for r in (n1, n2, n3):
        output_rows.append(_make_row(r, "normal", _normal_source(r)))

    # other_abnormal: any 3
    other_rows = [r for r in rows_list if list(r["labels"]) == ["other_abnormal"]]
    picked_other = _pick_many(other_rows, 3, used_ids, rng)
    for r in picked_other:
        src = "override" if r["study_id"] in MANUAL_STUDY_OVERRIDES else (
            "mesh" if len(r["mesh_tags"]) > 0 else "text"
        )
        output_rows.append(_make_row(r, "other_abnormal", src))

    return pd.DataFrame(output_rows, columns=COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create 51-row hand_check.csv.")
    parser.add_argument("--studies", type=Path, default=DEFAULT_STUDIES_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    studies_df = pd.read_parquet(args.studies)
    hc_df = build_hand_check(studies_df, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    hc_df.to_csv(args.out, index=False)
    print(f"Saved {args.out} ({len(hc_df)} rows)")


if __name__ == "__main__":
    main()
