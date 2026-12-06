"""Score a filled hand_check.csv and print precision overall, by source, and hedged vs not."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DEFAULT_HAND_CHECK_PATH = Path("data/processed/hand_check.csv")


@dataclass(frozen=True)
class PrecisionStats:
    """Precision counts (y / (y + n)) with unsure tracked separately."""

    y: int
    n: int
    unsure: int

    @property
    def precision(self) -> float | None:
        denom = self.y + self.n
        return (self.y / denom) if denom > 0 else None

    def format_line(self, label: str) -> str:
        pct = f"{self.precision * 100:.1f}%" if self.precision is not None else "n/a"
        return f"{label:18s}: {pct:>6s}  (y={self.y}, n={self.n}, unsure={self.unsure})"


def _compute_stats(df: pd.DataFrame) -> PrecisionStats:
    vals = df["correct"].fillna("").astype(str).str.strip().str.lower()
    return PrecisionStats(
        y=int((vals == "y").sum()),
        n=int((vals == "n").sum()),
        unsure=int((vals == "unsure").sum()),
    )


def summarize_hand_check(df: pd.DataFrame) -> dict[str, object]:
    """Compute overall, by-source, and hedged-vs-not precision stats."""
    vals = df["correct"].fillna("").astype(str).str.strip().str.lower()
    filled = df[vals.isin({"y", "n", "unsure"})]
    unfilled_count = int((~vals.isin({"y", "n", "unsure"})).sum())

    by_source = {
        src: _compute_stats(filled[filled["source"].astype(str).str.strip().str.lower() == src])
        for src in ("mesh", "text", "override")
        if (filled["source"].astype(str).str.strip().str.lower() == src).any()
    }
    by_hedged = {
        key: _compute_stats(filled[filled["hedged"].astype(str).str.strip().str.lower() == key])
        for key in ("y", "n")
        if (filled["hedged"].astype(str).str.strip().str.lower() == key).any()
    }
    return {
        "total_rows": len(df),
        "unfilled_rows": unfilled_count,
        "overall": _compute_stats(filled),
        "by_source": by_source,
        "by_hedged": by_hedged,
    }


def format_report(summary: dict[str, object]) -> str:
    """Format precision summary for console output."""
    lines = [
        f"Hand-check rows: {summary['total_rows']} (unfilled: {summary['unfilled_rows']})",
        summary["overall"].format_line("Overall"),  # type: ignore[union-attr]
        "By source:",
    ]
    for src, stats in summary["by_source"].items():  # type: ignore[union-attr]
        lines.append(f"  {stats.format_line(src)}")
    lines.append("Hedged vs not:")
    for key, stats in summary["by_hedged"].items():  # type: ignore[union-attr]
        name = "hedged (y)" if key == "y" else "not hedged (n)"
        lines.append(f"  {stats.format_line(name)}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score filled hand_check.csv precision.")
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_HAND_CHECK_PATH)
    args = parser.parse_args()

    df = pd.read_csv(args.path, keep_default_na=False)
    print(format_report(summarize_hand_check(df)))


if __name__ == "__main__":
    main()
