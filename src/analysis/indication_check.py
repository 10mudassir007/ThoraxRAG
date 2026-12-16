"""Check whether indication text is associated with each finding label.

For the non-empty indications, each label's positive studies are compared with its
negative studies on whether the indication contains a keyword for that label.
Labeler regex patterns are reused when they import cleanly; simple keyword lists
are the fallback, and labels without a labeler pattern (normal, other_abnormal) use
the lists printed at the bottom of the output.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.labeler import label_dataframe

DEFAULT_STUDIES_PARQUET = Path("data/processed/studies.parquet")
DEFAULT_OUT_CSV = Path("results/indication_check.csv")
TOP_INDICATIONS = 20

# Fallback keyword lists, used for labels the labeler has no pattern for and if the
# private labeler patterns cannot be imported. Printed by the script.
FALLBACK_KEYWORDS: dict[str, tuple[str, ...]] = {
    "normal": ("normal", "negative", "clear", "unremarkable", "no acute", "routine"),
    "other_abnormal": (
        "abnormal",
        "fracture",
        "scoliosis",
        "hernia",
        "deformity",
        "thickening",
        "widening",
        "postoperative",
        "thoracotomy",
    ),
    "degenerative_spine": ("degenerative", "spondylosis", "osteophyte"),
    "calcified_granuloma": ("granuloma", "calcified"),
    "opacity_consolidation": ("opacity", "consolidation", "infiltrate", "pneumonia", "airspace"),
    "medical_device": ("catheter", "pacemaker", "sternotomy", "tube", "stent", "picc", "port"),
    "atelectasis": ("atelectasis", "collapse"),
    "cardiomegaly": ("cardiomegaly", "enlarged heart", "cardiac enlargement"),
    "hypoinflation": ("hypoinflation", "low lung volumes", "underinflated"),
    "hyperinflation_emphysema": ("hyperinflation", "emphysema", "copd", "hyperexpanded"),
    "scarring_fibrosis": ("scarring", "fibrosis", "fibrotic", "scar"),
    "tortuous_aorta": ("tortuous aorta", "aortic tortuosity", "unfolded aorta", "ectatic aorta"),
    "vascular_calcification": ("calcification", "atherosclerosis", "calcified aorta"),
    "pleural_effusion_or_blunting": ("effusion", "blunting", "costophrenic"),
    "nodule_mass": ("nodule", "mass"),
    "interstitial_opacity": ("interstitial", "reticular", "reticulonodular"),
    "edema_congestion": ("edema", "congestion", "chf", "heart failure", "cephalization", "kerley"),
}


def label_matchers(labels: list[str]) -> tuple[dict[str, re.Pattern[str]], bool, list[str]]:
    """Return (matcher per label, whether labeler patterns loaded, fallback labels)."""
    try:
        from src.data.labeler import _ABNORMAL_BLOCKER_RE, _TEXT_RULES
    except ImportError:
        _TEXT_RULES = {}
        _ABNORMAL_BLOCKER_RE = None
        loaded = False
    else:
        loaded = True

    matchers: dict[str, re.Pattern[str]] = dict(_TEXT_RULES)
    if _ABNORMAL_BLOCKER_RE is not None:
        matchers["other_abnormal"] = _ABNORMAL_BLOCKER_RE

    fallback_labels: list[str] = []
    for label in labels:
        if label in matchers:
            continue
        keywords = FALLBACK_KEYWORDS.get(label)
        if not keywords:
            raise ValueError(f"no keyword matcher available for label {label!r}")
        fallback_labels.append(label)
        matchers[label] = re.compile(
            r"\b(?:" + "|".join(re.escape(word) for word in keywords) + r")\b",
            re.IGNORECASE,
        )
    return matchers, loaded, fallback_labels


def indication_stats(
    labeled: pd.DataFrame,
    matchers: dict[str, re.Pattern[str]],
    labels: list[str],
) -> pd.DataFrame:
    """Compute per-label keyword coverage in non-empty indications."""
    indications = labeled["indication"].fillna("").astype(str).str.strip()
    subset = labeled[indications != ""].copy()
    subset["indication"] = indications[indications != ""]

    rows: list[dict[str, object]] = []
    for label in labels:
        positives = subset["labels"].map(lambda tags, label=label: label in tags).to_numpy()
        matches = subset["indication"].map(
            lambda text, matcher=matchers[label]: bool(matcher.search(text))
        ).to_numpy()

        n_pos = int(positives.sum())
        n_neg = int((~positives).sum())
        matching_pos = int((positives & matches).sum())
        matching_neg = int((~positives & matches).sum())
        pos_fraction = (matching_pos / n_pos) if n_pos else np.nan
        neg_fraction = (matching_neg / n_neg) if n_neg else np.nan
        if n_pos and n_neg and matching_neg == 0:
            lift = np.inf if matching_pos else np.nan
        elif n_pos and n_neg and matching_neg > 0:
            lift = pos_fraction / neg_fraction
        else:
            lift = np.nan

        rows.append(
            {
                "label": label,
                "n_positives": n_pos,
                "matching_positives": matching_pos,
                "positive_fraction": pos_fraction,
                "n_negatives": n_neg,
                "negative_fraction": neg_fraction,
                "lift": lift,
            }
        )

    return pd.DataFrame(rows).sort_values("lift", ascending=False, na_position="last", kind="stable")


def top_indications(indications: pd.Series, n: int = TOP_INDICATIONS) -> pd.Series:
    """Most frequent distinct indications, lowercased with digits stripped."""
    normalized = (
        indications.fillna("")
        .astype(str)
        .str.lower()
        .str.replace(r"\d+", "", regex=True)
        .str.strip()
    )
    normalized = normalized[normalized != ""]
    return normalized.value_counts().head(n)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare keyword coverage in indications for each finding label."
    )
    parser.add_argument("--studies-parquet", type=Path, default=DEFAULT_STUDIES_PARQUET)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    args = parser.parse_args()

    studies = pd.read_parquet(args.studies_parquet)
    labeled = label_dataframe(studies)
    labels = sorted({label for tags in labeled["labels"] for label in tags})
    matchers, loaded_labeler, fallback_labels = label_matchers(labels)

    table = indication_stats(labeled, matchers, labels)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out_csv, index=False)

    print(
        "Labeler regex patterns loaded: "
        f"{loaded_labeler} (used for {len(labels) - len(fallback_labels)} labels; "
        "other_abnormal uses the labeler's abnormal-language regex)"
    )
    if fallback_labels:
        print("Fallback keyword lists used:")
        for label in fallback_labels:
            print(f"  {label}: {', '.join(FALLBACK_KEYWORDS[label])}")
    print(f"Matched {len(table)} labels on non-empty indications")
    print(f"Wrote {args.out_csv}")
    print()
    display = table.copy()
    display["positive_fraction"] = display["positive_fraction"].map("{:.3f}".format)
    display["negative_fraction"] = display["negative_fraction"].map("{:.3f}".format)
    display["lift"] = display["lift"].map(
        lambda value: "inf" if value == np.inf else ("n/a" if pd.isna(value) else f"{value:.2f}")
    )
    print(display.to_string(index=False))

    print()
    print(f"{TOP_INDICATIONS} most frequent distinct indications (lowercased, digits stripped):")
    top = top_indications(labeled["indication"])
    top_frame = top.rename_axis("indication").reset_index(name="count")
    print(top_frame.to_string(index=False, max_colwidth=None))


if __name__ == "__main__":
    main()
