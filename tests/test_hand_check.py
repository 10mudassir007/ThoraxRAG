"""Tests for hand_check.csv generation and scoring."""

from pathlib import Path

import pandas as pd

from src.data.build_hand_check import COLUMNS, TRACKED_FINDINGS, build_hand_check
from src.data.score_hand_check import summarize_hand_check

STUDIES_PARQUET = Path("data/processed/studies.parquet")
# Minimal committed subset so the builder test runs in CI without the full data.
FIXTURE_PARQUET = Path(__file__).parent / "fixtures" / "studies.parquet"
STUDIES_PATH = STUDIES_PARQUET if STUDIES_PARQUET.is_file() else FIXTURE_PARQUET


def test_build_hand_check_structure_and_counts() -> None:
    studies = pd.read_parquet(STUDIES_PATH)
    hc = build_hand_check(studies, seed=42)

    assert len(hc) == 51
    assert list(hc.columns) == COLUMNS
    assert set(hc["label"]) == set(TRACKED_FINDINGS) | {"normal", "other_abnormal"}
    assert (hc["label"].value_counts() == 3).all()
    assert set(hc["source"]).issubset({"mesh", "text", "override"})
    assert set(hc["hedged"]).issubset({"y", "n"})
    assert (hc["correct"] == "").all()
    assert (hc["note"] == "").all()

    # normal must include 1 MeSH, 1 No Indexing, and 1 any
    norm_rows = hc[hc["label"] == "normal"]
    assert "mesh" in set(norm_rows["source"])
    assert set(norm_rows["source"]) & {"text", "override"}


def test_score_hand_check_precision(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [
            {"study_id": "S1", "label": "cardiomegaly", "source": "mesh", "hedged": "n", "findings": "", "impression": "", "correct": "y", "note": ""},
            {"study_id": "S2", "label": "atelectasis", "source": "text", "hedged": "y", "findings": "", "impression": "", "correct": "n", "note": "fp"},
            {"study_id": "S3", "label": "normal", "source": "text", "hedged": "n", "findings": "", "impression": "", "correct": "y", "note": ""},
            {"study_id": "S4", "label": "nodule_mass", "source": "text", "hedged": "y", "findings": "", "impression": "", "correct": "unsure", "note": ""},
            {"study_id": "S5", "label": "normal", "source": "override", "hedged": "n", "findings": "", "impression": "", "correct": "y", "note": ""},
        ]
    )
    csv_path = tmp_path / "hc.csv"
    df.to_csv(csv_path, index=False)
    loaded = pd.read_csv(csv_path, keep_default_na=False)
    summary = summarize_hand_check(loaded)

    assert summary["total_rows"] == 5
    assert summary["unfilled_rows"] == 0
    assert summary["overall"].y == 3
    assert summary["overall"].n == 1
    assert summary["overall"].unsure == 1
    assert summary["overall"].precision == 0.75
    assert summary["by_source"]["mesh"].precision == 1.0
    assert summary["by_source"]["text"].precision == 0.5
    assert summary["by_source"]["override"].precision == 1.0
    assert summary["by_hedged"]["y"].precision == 0.0
    assert summary["by_hedged"]["n"].precision == 1.0
