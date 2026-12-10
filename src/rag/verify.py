"""Post-generation verification.

Every cited ID must be in the retrieved set and every number must be one of the
computed stats.  Failing sentences are dropped (and recorded) rather than shown.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.rag.config import SIMILAR_CASE_RE
from src.rag.corpus import RagCorpus
from src.rag.stats import NumberLedger

CITATION_RE = re.compile(r"\[(CXR\d+)\]")
NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


@dataclass
class VerifyResult:
    answer: str
    citations: list[str] = field(default_factory=list)
    valid_citations: int = 0
    total_citations: int = 0
    total_sentences: int = 0
    dropped_sentences: list[str] = field(default_factory=list)
    uncited_claims: list[str] = field(default_factory=list)
    numeric_claims: int = 0
    numeric_ok: int = 0
    issues: list[str] = field(default_factory=list)
    status: str = "ok"

    @property
    def unsupported_sentence_rate(self) -> float:
        if self.total_sentences == 0:
            return 0.0
        return len(self.dropped_sentences) / self.total_sentences

    @property
    def citation_validity(self) -> float:
        if self.total_citations == 0:
            return 0.0
        return self.valid_citations / self.total_citations

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "citations": self.citations,
            "citation_validity": round(self.citation_validity, 4),
            "total_citations": self.total_citations,
            "valid_citations": self.valid_citations,
            "total_sentences": self.total_sentences,
            "dropped_sentences": self.dropped_sentences,
            "unsupported_sentence_rate": round(self.unsupported_sentence_rate, 4),
            "uncited_claims": self.uncited_claims,
            "numeric_claims": self.numeric_claims,
            "numeric_ok": self.numeric_ok,
            "issues": self.issues,
        }


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [part.strip() for part in parts if part.strip()]


def _numbers(sentence_without_citations: str) -> list[float]:
    return [
        float(match.replace(",", "")) for match in NUMBER_RE.findall(sentence_without_citations)
    ]


def verify_answer(
    answer: str,
    *,
    allowed_ids: set[str],
    image_ledger: NumberLedger,
    text_ledger: NumberLedger,
    shared_ledger: NumberLedger,
    has_image_arm: bool,
    corpus: RagCorpus,
) -> VerifyResult:
    """Drop sentences with unknown citations or non-stat numbers."""
    result = VerifyResult(answer="")
    kept: list[str] = []

    for sentence in _sentences(answer):
        result.total_sentences += 1
        cited = CITATION_RE.findall(sentence)
        invalid = [study_id for study_id in cited if study_id not in allowed_ids]
        result.total_citations += len(cited)
        result.valid_citations += len(cited) - len(invalid)

        without_citations = CITATION_RE.sub("", sentence)
        numbers = _numbers(without_citations)
        result.numeric_claims += len(numbers)
        bad_numbers = []
        claims_similar = bool(SIMILAR_CASE_RE.search(sentence))
        for number in numbers:
            if claims_similar:
                ok = has_image_arm and image_ledger.allows(number)
            else:
                ok = (
                    image_ledger.allows(number)
                    or text_ledger.allows(number)
                    or shared_ledger.allows(number)
                )
            if ok:
                result.numeric_ok += 1
            else:
                bad_numbers.append(number)

        if not cited and numbers:
            result.uncited_claims.append(sentence)

        reasons = []
        if invalid:
            reasons.append(f"unknown citation(s): {', '.join(sorted(set(invalid)))}")
        if bad_numbers:
            reasons.append(
                "number(s) not in computed stats: "
                + ", ".join(f"{value:g}" for value in bad_numbers)
            )
        if numbers and not cited:
            reasons.append("numeric claim without a citation")
        if claims_similar and not has_image_arm and numbers:
            reasons.append("similar-case claim without an image arm")

        if reasons:
            result.dropped_sentences.append(sentence)
            result.issues.extend(f"{sentence!r}: {reason}" for reason in reasons)
        else:
            kept.append(sentence)

    result.answer = " ".join(kept).strip()
    result.citations = sorted(set(CITATION_RE.findall(answer)))
    if not result.answer:
        result.status = "insufficient_evidence"
    return result