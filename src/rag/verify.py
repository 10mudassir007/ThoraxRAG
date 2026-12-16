"""Post-generation verification.

Every cited ID must be in the retrieved set and every number must be one of the
computed stats.  Failing sentences are dropped (and recorded) rather than shown.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.rag.config import (
    ATTRIBUTION_RE,
    NEGATION_RE,
    SIMILAR_CASE_RE,
    UNSAFE_OUTPUT_RE,
)
from src.rag.corpus import RagCorpus
from src.rag.stats import NumberLedger

CITATION_RE = re.compile(r"\[((?:CXR\d+)(?:\s*[,;]\s*CXR\d+)*)\]")
CITATION_ID_RE = re.compile(r"CXR\d+")
BARE_ID_RE = re.compile(r"\bCXR\d+\b")
NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
# Placeholders some models write for aggregate stats instead of case IDs.
PLACEHOLDER_RE = re.compile(
    r"\[(?:computed|label|stats?|evidence|source)[^\]]*\]", re.IGNORECASE
)
# A sentence with numbers is a stats claim only when it explicitly talks about
# the code-computed stats; those numbers are supported by the ledger itself, so
# they do not need a case citation.
STATS_CLAIM_RE = re.compile(
    r"\b(computed|stats?|base rate|corpus)\b", re.IGNORECASE
)
# A sentence about the text/report section is not a claim about visually
# similar cases, so its numbers may use the text ledger.
TEXT_SECTION_RE = re.compile(
    r"\b(text[- ]?(?:matched|similar|arm|section)|"
    r"report[- ]?(?:matched|similar|arm|section)|description|reports?)\b",
    re.IGNORECASE,
)
TEXT_ONLY_CASE_RE = re.compile(
    r"\b(retrieved cases|these cases|the cases)\b", re.IGNORECASE
)
TEXT_STATS_CASE_RE = re.compile(
    r"\b(?:text|report)[- ]?(?:matched|similar) cases?\b", re.IGNORECASE
)
IMAGE_CLAIM_RE = re.compile(r"\bsimilar cases?\b|\bneighbou?rs\b", re.IGNORECASE)


def _citation_ids(sentence: str) -> list[str]:
    """All unique CXR IDs, from bracketed groups or bare mentions."""
    grouped = [
        study_id
        for group in CITATION_RE.findall(sentence)
        for study_id in CITATION_ID_RE.findall(group)
    ]
    return list(dict.fromkeys(grouped + BARE_ID_RE.findall(sentence)))


def strip_citations(text: str) -> str:
    """Remove bracketed and bare CXR IDs so their digits are not counted."""
    return BARE_ID_RE.sub(" ", CITATION_RE.sub(" ", text))


def _normalise_citations(sentence: str) -> str:
    """Give every CXR ID its own bracket so the UI can link each one."""
    text = CITATION_RE.sub(
        lambda match: "".join(
            f"[{study_id}]" for study_id in CITATION_ID_RE.findall(match.group(1))
        ),
        sentence,
    )
    return re.sub(
        r"(?<!\[)\bCXR\d+\b(?!\])", lambda match: f"[{match.group(0)}]", text
    )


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


def _scoped_ledger(
    sentence: str, label_values: dict[str, NumberLedger] | None
) -> NumberLedger | None:
    """The label-specific ledger when a sentence names exactly one finding."""
    if not label_values:
        return None
    lowered = sentence.lower()
    mentioned = [
        label
        for label in label_values
        if re.search(rf"\b{re.escape(label.replace('_', ' '))}\b", lowered)
    ]
    if len(mentioned) == 1:
        return label_values[mentioned[0]]
    return None


def unsafe_output_reason(sentence: str) -> str | None:
    """Why a sentence must not be shown, or None.

    Directives, dosing, and diagnosis/treatment/prognosis about the user or a
    patient are always dropped.  Third-person attribution ("your X-ray", "the
    patient") is dropped unless the sentence is a negation/disclaimer.
    """
    if UNSAFE_OUTPUT_RE.search(sentence):
        return "unsafe content: advice, diagnosis or patient-specific claim"
    if ATTRIBUTION_RE.search(sentence) and not NEGATION_RE.search(sentence):
        return "unsafe content: refers to the user's or a patient's case"
    return None


def verify_answer(
    answer: str,
    *,
    allowed_ids: set[str],
    image_ledger: NumberLedger,
    text_ledger: NumberLedger,
    shared_ledger: NumberLedger,
    has_image_arm: bool,
    corpus: RagCorpus,
    label_values: dict[str, NumberLedger] | None = None,
) -> VerifyResult:
    """Drop sentences with unsafe content, unknown citations, or stray numbers.

    ``label_values`` optionally maps a tracked finding (underscore form) to the
    numbers a sentence about that finding may use.  When a sentence names exactly
    one such finding, its numbers must come from that finding's own ledger.
    """
    result = VerifyResult(answer="")
    kept: list[str] = []

    for sentence in _sentences(answer):
        sentence = PLACEHOLDER_RE.sub("", sentence).strip()
        result.total_sentences += 1
        cited = _citation_ids(sentence)
        invalid = [study_id for study_id in cited if study_id not in allowed_ids]
        result.total_citations += len(cited)
        result.valid_citations += len(cited) - len(invalid)

        without_citations = strip_citations(sentence)
        numbers = _numbers(without_citations)
        result.numeric_claims += len(numbers)
        stats_claim = bool(numbers) and (
            bool(STATS_CLAIM_RE.search(sentence))
            or (
                not has_image_arm
                and bool(
                    TEXT_ONLY_CASE_RE.search(sentence)
                    or TEXT_STATS_CASE_RE.search(sentence)
                )
            )
        )
        scoped_ledger = _scoped_ledger(sentence, label_values)
        bad_numbers = []
        claims_similar = bool(SIMILAR_CASE_RE.search(sentence)) and not bool(
            TEXT_SECTION_RE.search(sentence)
        )
        if not has_image_arm and not IMAGE_CLAIM_RE.search(sentence):
            claims_similar = False
        for number in numbers:
            if scoped_ledger is not None:
                ok = scoped_ledger.allows(number)
            elif claims_similar:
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

        if not cited and numbers and not stats_claim:
            result.uncited_claims.append(sentence)

        reasons = []
        unsafe = unsafe_output_reason(sentence)
        if unsafe:
            reasons.append(unsafe)
        if invalid:
            reasons.append(f"unknown citation(s): {', '.join(sorted(set(invalid)))}")
        if bad_numbers:
            reasons.append(
                "number(s) not in computed stats: "
                + ", ".join(f"{value:g}" for value in bad_numbers)
            )
        if numbers and not cited and not stats_claim:
            reasons.append("numeric claim without a citation")
        if claims_similar and not has_image_arm and numbers:
            reasons.append("similar-case claim without an image arm")

        if reasons:
            result.dropped_sentences.append(sentence)
            result.issues.extend(f"{sentence!r}: {reason}" for reason in reasons)
        else:
            kept.append(_normalise_citations(sentence))

    result.answer = " ".join(kept).strip()
    # Citations must describe the kept text, not the raw generation.
    result.citations = sorted(set(_citation_ids(result.answer)))
    if not result.answer:
        result.status = "insufficient_evidence"
    return result