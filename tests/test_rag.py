"""Unit tests for the RAG guardrails (no Qdrant or model needed)."""

from __future__ import annotations

from src.rag import config
from src.rag.corpus import RagCorpus
from src.rag.generate import generate_template
from src.rag.stats import NumberLedger, section_stats
from src.rag.verify import verify_answer

CORPUS = RagCorpus(
    studies={},
    label_names=("cardiomegaly", "atelectasis"),
    base_counts={"cardiomegaly": 1, "atelectasis": 2},
    n_studies=10,
    studies_total=12,
    studies_without_images=2,
)


def _verify(answer: str, allowed: set[str] | None = None, ledger: set[float] | None = None):
    values = ledger or {1.0, 2.0, 10.0}
    return verify_answer(
        answer,
        allowed_ids=allowed or {"CXR1", "CXR2"},
        image_ledger=NumberLedger(values),
        text_ledger=NumberLedger(values),
        shared_ledger=NumberLedger({10.0}),
        has_image_arm=True,
        corpus=CORPUS,
    )


def test_valid_answer_is_kept() -> None:
    result = _verify("One of 10 cases shows cardiomegaly [CXR1].")
    assert result.answer == "One of 10 cases shows cardiomegaly [CXR1]."
    assert result.citation_validity == 1.0
    assert result.unsupported_sentence_rate == 0.0


def test_unknown_citation_drops_sentence() -> None:
    result = _verify("One case shows cardiomegaly [CXR9].")
    assert result.answer == ""
    assert result.status == "insufficient_evidence"
    assert len(result.dropped_sentences) == 1


def test_number_outside_stats_drops_sentence() -> None:
    result = _verify("7 of 10 cases show cardiomegaly [CXR1].")
    assert result.answer == ""
    assert "not in computed stats" in result.issues[0]


def test_numeric_claim_without_citation_drops_sentence() -> None:
    result = _verify("2 of 10 cases show atelectasis.")
    assert result.answer == ""
    assert result.uncited_claims
    assert any("without a citation" in issue for issue in result.issues)


def test_meta_sentence_is_not_dropped() -> None:
    result = _verify("These are similar past cases, not your case.")
    assert result.answer == "These are similar past cases, not your case."


def test_section_stats_counts_and_base_rates() -> None:
    cases = [
        {"study_id": "CXR1", "labels": ["cardiomegaly"]},
        {"study_id": "CXR2", "labels": ["cardiomegaly", "atelectasis"]},
    ]
    stats = section_stats("image", cases, CORPUS)
    rows = {row.label: row for row in stats.rows}
    assert stats.n_cases == 2
    assert rows["cardiomegaly"].count == 2
    assert rows["cardiomegaly"].fraction == 1.0
    assert rows["cardiomegaly"].base_rate == 0.1
    assert rows["atelectasis"].count == 1


def test_unsafe_questions_are_refused() -> None:
    assert config.UNSAFE_RE.search("Should I take antibiotics for this?")
    assert config.UNSAFE_RE.search("What is the prognosis for this patient?")
    assert not config.UNSAFE_RE.search(
        "Do cases similar to this study also show cardiomegaly?"
    )


def test_template_answer_passes_verification() -> None:
    corpus = RagCorpus(
        studies={},
        label_names=("cardiomegaly", "atelectasis"),
        base_counts={"cardiomegaly": 3, "atelectasis": 2},
        n_studies=10,
        studies_total=10,
        studies_without_images=0,
    )
    cases = [
        {"study_id": "CXR1", "labels": ["cardiomegaly"], "images": [{"image_id": "a"}]},
        {"study_id": "CXR2", "labels": ["atelectasis"], "images": [{"image_id": "b"}]},
        {"study_id": "CXR3", "labels": [], "images": [{"image_id": "c"}]},
    ]
    stats = [section_stats("image", cases, corpus)]
    answer = generate_template(
        "Do similar cases also show cardiomegaly?", {"image": cases}, stats, corpus
    )
    result = verify_answer(
        answer,
        allowed_ids={"CXR1", "CXR2", "CXR3"},
        image_ledger=NumberLedger({3.0, 2.0, 1.0, 0.0, 30.0, 20.0, 10.0, 33.3}),
        text_ledger=NumberLedger(set()),
        shared_ledger=NumberLedger({10.0}),
        has_image_arm=True,
        corpus=corpus,
    )
    assert result.answer
    assert result.citation_validity == 1.0
    assert not result.dropped_sentences