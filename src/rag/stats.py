"""Computed label statistics for retrieved sections.

The LLM never counts anything.  For each section we count how many retrieved
studies carry each of the 17 tracked labels and pair that with the corpus base
rate over the 3,851 image-backed studies.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.rag.corpus import RagCorpus


@dataclass(frozen=True)
class LabelStat:
    label: str
    count: int
    fraction: float
    base_count: int
    base_rate: float

    def to_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "count": self.count,
            "fraction": round(self.fraction, 6),
            "base_count": self.base_count,
            "base_rate": round(self.base_rate, 6),
        }


@dataclass(frozen=True)
class SectionStats:
    section: str
    n_cases: int
    rows: tuple[LabelStat, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "section": self.section,
            "n_cases": self.n_cases,
            "labels": [row.to_dict() for row in self.rows],
        }


def section_stats(
    section: str, cases: list[dict], corpus: RagCorpus
) -> SectionStats:
    """Label counts for one section plus corpus base rates."""
    n_cases = len(cases)
    counts = {label: 0 for label in corpus.label_names}
    for case in cases:
        for label in case.get("labels") or []:
            if label in counts:
                counts[label] += 1

    rows = tuple(
        LabelStat(
            label=label,
            count=counts[label],
            fraction=(counts[label] / n_cases) if n_cases else 0.0,
            base_count=corpus.base_counts.get(label, 0),
            base_rate=corpus.base_rate(label),
        )
        for label in sorted(
            corpus.label_names, key=lambda name: (-counts[name], name)
        )
    )
    return SectionStats(section=section, n_cases=n_cases, rows=rows)


def stats_from_dicts(payload: list[dict]) -> list[SectionStats]:
    """Rebuild SectionStats from a serialized pipeline payload (for eval)."""
    rebuilt = []
    for section in payload:
        rows = tuple(
            LabelStat(
                label=str(row["label"]),
                count=int(row["count"]),
                fraction=float(row["fraction"]),
                base_count=int(row["base_count"]),
                base_rate=float(row["base_rate"]),
            )
            for row in section["labels"]
        )
        rebuilt.append(
            SectionStats(
                section=str(section["section"]),
                n_cases=int(section["n_cases"]),
                rows=rows,
            )
        )
    return rebuilt


class NumberLedger:
    """Numeric values an answer may legitimately use."""

    def __init__(self, values: set[float]):
        self.values = values

    def allows(self, number: float) -> bool:
        for value in self.values:
            if abs(number - value) <= 1e-9:
                return True
            if abs(number - value) <= 0.051:  # one-decimal percentage rounding
                return True
        return False


def _add_stats(values: set[float], stats: SectionStats) -> None:
    values.add(float(stats.n_cases))
    for row in stats.rows:
        values.add(float(row.count))
        values.add(float(row.base_count))
        values.add(round(row.fraction * 100.0, 1))
        values.add(round(row.base_rate * 100.0, 1))
        values.add(round(row.fraction, 3))
        values.add(round(row.base_rate, 3))


def build_ledgers(
    sections: list[SectionStats], corpus: RagCorpus
) -> tuple[NumberLedger, NumberLedger, NumberLedger]:
    """Return (image ledger, text ledger, shared corpus ledger)."""
    shared = {float(corpus.n_studies), float(corpus.studies_total)}
    image_values = set(shared)
    text_values = set(shared)
    for stats in sections:
        target = image_values if stats.section == "image" else text_values
        _add_stats(target, stats)
    return NumberLedger(image_values), NumberLedger(text_values), NumberLedger(shared)