"""Unit tests for the RAG guardrails (no Qdrant or model needed)."""

from __future__ import annotations

import sys
from types import SimpleNamespace

from src.rag import config
from src.rag import generate
from src.rag.confidence import case_contexts, heuristic_confidence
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


def test_grouped_citations_are_split_and_validated() -> None:
    result = _verify("Case one [CXR1, CXR2] shows it.")
    assert result.answer == "Case one [CXR1][CXR2] shows it."
    assert result.citations == ["CXR1", "CXR2"]
    assert result.citation_validity == 1.0


def test_text_section_stats_use_text_ledger() -> None:
    result = verify_answer(
        "The text-similar cases show 2 of 10 cases (20.0%) [CXR1].",
        allowed_ids={"CXR1"},
        image_ledger=NumberLedger({1.0, 10.0}),
        text_ledger=NumberLedger({2.0, 10.0, 20.0}),
        shared_ledger=NumberLedger({10.0}),
        has_image_arm=False,
        corpus=CORPUS,
    )
    assert result.answer
    assert not result.dropped_sentences


def test_text_only_retrieved_cases_count_is_kept() -> None:
    result = verify_answer(
        "None of the 8 retrieved cases carry a cardiomegaly label (0/8).",
        allowed_ids={"CXR1"},
        image_ledger=NumberLedger({1.0, 10.0}),
        text_ledger=NumberLedger({0.0, 8.0}),
        shared_ledger=NumberLedger({10.0}),
        has_image_arm=False,
        corpus=CORPUS,
    )
    assert result.answer
    assert not result.dropped_sentences


def test_report_matched_cases_count_is_kept() -> None:
    result = verify_answer(
        "Among the 8 report-matched cases, none carry cardiomegaly (0/8, 0.0%).",
        allowed_ids={"CXR1"},
        image_ledger=NumberLedger({1.0, 10.0}),
        text_ledger=NumberLedger({0.0, 8.0}),
        shared_ledger=NumberLedger({10.0}),
        has_image_arm=False,
        corpus=CORPUS,
    )
    assert result.answer
    assert not result.dropped_sentences


def test_text_only_similar_cases_prevalence_claim_is_dropped() -> None:
    result = verify_answer(
        "5 of the 8 similar cases show cardiomegaly.",
        allowed_ids={"CXR1"},
        image_ledger=NumberLedger({5.0, 8.0}),
        text_ledger=NumberLedger({5.0, 8.0}),
        shared_ledger=NumberLedger(set()),
        has_image_arm=False,
        corpus=CORPUS,
    )
    assert result.answer == ""
    assert any("without an image arm" in issue for issue in result.issues)


def test_computed_stats_claim_without_case_citation_is_kept() -> None:
    result = _verify(
        "The computed label stats show 2 of 10 cases (20.0%).",
        ledger={1.0, 2.0, 10.0, 20.0},
    )
    assert result.answer
    assert not result.dropped_sentences
    assert result.uncited_claims == []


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


def test_llm_provider_prefers_gemini(monkeypatch) -> None:
    monkeypatch.setattr(generate.config, "GEMINI_API_KEY", "g-key")
    monkeypatch.setattr(generate.config, "GEMINI_MODEL", "g-model")
    monkeypatch.setattr(generate.config, "GROQ_API_KEY", "q-key")
    monkeypatch.setattr(generate.config, "GROQ_MODEL", "q-model")
    assert generate.llm_provider() == "gemini"
    assert generate.llm_status()["primary"] == "gemini"


def test_llm_provider_uses_groq_when_gemini_missing(monkeypatch) -> None:
    monkeypatch.setattr(generate.config, "GEMINI_API_KEY", "")
    monkeypatch.setattr(generate.config, "GEMINI_MODEL", "")
    monkeypatch.setattr(generate.config, "GROQ_API_KEY", "q-key")
    monkeypatch.setattr(generate.config, "GROQ_MODEL", "q-model")
    assert generate.llm_provider() == "groq"
    assert generate.llm_available() is True


def test_llm_provider_none_when_unconfigured(monkeypatch) -> None:
    for name in ("GEMINI_API_KEY", "GEMINI_MODEL", "GROQ_API_KEY", "GROQ_MODEL"):
        monkeypatch.setattr(generate.config, name, "")
    assert generate.llm_provider() is None
    assert generate.llm_available() is False
    reason = generate.missing_llm_reason()
    assert "GEMINI_API_KEY" in reason and "GROQ_API_KEY" in reason


def test_generate_llm_falls_back_to_groq(monkeypatch) -> None:
    monkeypatch.setattr(generate, "gemini_available", lambda: True)
    monkeypatch.setattr(generate, "groq_available", lambda: True)

    def boom(*_args):
        raise RuntimeError("quota")

    monkeypatch.setattr(generate, "generate_gemini", boom)
    monkeypatch.setattr(generate, "generate_groq", lambda *_: "groq answer")
    text, provider, fallback = generate.generate_llm("q", "ctx")
    assert (text, provider, fallback) == ("groq answer", "groq", "gemini")


def test_generate_llm_prefers_gemini(monkeypatch) -> None:
    monkeypatch.setattr(generate, "gemini_available", lambda: True)
    monkeypatch.setattr(generate, "groq_available", lambda: True)
    monkeypatch.setattr(generate, "generate_gemini", lambda *_: "gemini answer")
    monkeypatch.setattr(generate, "generate_groq", lambda *_: "groq answer")
    text, provider, fallback = generate.generate_llm("q", "ctx")
    assert (text, provider, fallback) == ("gemini answer", "gemini", None)


def test_groq_call_caps_tokens_and_lowers_reasoning(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class DummyCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            message = SimpleNamespace(content=" grounded answer ")
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    class DummyGroq:
        def __init__(self, api_key):
            self.api_key = api_key
            self.chat = SimpleNamespace(completions=DummyCompletions())

    monkeypatch.setitem(sys.modules, "groq", SimpleNamespace(Groq=DummyGroq))
    monkeypatch.setattr(generate.config, "GROQ_API_KEY", "key")
    monkeypatch.setattr(generate.config, "GROQ_MODEL", "model")

    assert generate.generate_groq("q", "ctx") == "grounded answer"
    assert captured["reasoning_effort"] == generate.config.GROQ_REASONING_EFFORT
    assert captured["reasoning_format"] == "hidden"
    assert (
        captured["max_completion_tokens"]
        == generate.config.GROQ_MAX_COMPLETION_TOKENS
    )
    assert "max_tokens" not in captured


def test_groq_retries_without_reasoning_when_content_is_empty(monkeypatch) -> None:
    efforts: list[str] = []

    class DummyCompletions:
        def create(self, **kwargs):
            efforts.append(kwargs["reasoning_effort"])
            content = "" if len(efforts) == 1 else "answer"
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
            )

    class DummyGroq:
        def __init__(self, api_key):
            self.chat = SimpleNamespace(completions=DummyCompletions())

    monkeypatch.setitem(sys.modules, "groq", SimpleNamespace(Groq=DummyGroq))
    monkeypatch.setattr(generate.config, "GROQ_API_KEY", "key")
    monkeypatch.setattr(generate.config, "GROQ_MODEL", "model")

    assert generate.generate_groq("q", "ctx") == "answer"
    assert efforts == [generate.config.GROQ_REASONING_EFFORT, "none"]


def test_heuristic_confidence_is_bounded() -> None:
    verification = _verify("One of 10 cases shows cardiomegaly [CXR1].")
    sections = {
        "image": [
            {
                "study_id": "CXR1",
                "score": 0.8,
                "labels": ["cardiomegaly"],
                "findings": "Heart size normal.",
                "impression": "No cardiomegaly.",
            }
        ]
    }
    confidence = heuristic_confidence(verification, sections)
    assert 0.0 <= confidence["score"] <= 1.0
    assert confidence["method"] == "heuristic"
    assert "citation_validity" in confidence["components"]
    assert "retrieval_strength" in confidence["components"]


def test_case_contexts_include_labels_and_report() -> None:
    contexts = case_contexts(
        {
            "text": [
                {
                    "study_id": "CXR2",
                    "labels": ["atelectasis"],
                    "findings": "Low lung volumes.",
                    "impression": "Atelectasis.",
                }
            ]
        }
    )
    assert len(contexts) == 1
    assert "CXR2" in contexts[0]
    assert "atelectasis" in contexts[0]
    assert "FINDINGS:" in contexts[0]


def test_case_contexts_include_computed_stats() -> None:
    stats = [
        section_stats(
            "image",
            [{"study_id": "CXR1", "labels": ["cardiomegaly"]}],
            CORPUS,
        )
    ]
    contexts = case_contexts({"image": []}, stats)
    assert any("COMPUTED LABEL STATS" in context for context in contexts)
    assert any("cardiomegaly" in context and "base rate" in context for context in contexts)


def test_rerank_provider_auto_prefers_cohere(monkeypatch) -> None:
    from src.rag import rerank

    monkeypatch.setattr(rerank.config, "RERANK_PROVIDER", "auto")
    monkeypatch.setattr(rerank.config, "COHERE_API_KEY", "co-key")
    assert rerank.rerank_provider() == "cohere"


def test_rerank_provider_falls_back_to_local(monkeypatch) -> None:
    from src.rag import rerank

    monkeypatch.setattr(rerank.config, "RERANK_PROVIDER", "auto")
    monkeypatch.setattr(rerank.config, "COHERE_API_KEY", "")
    assert rerank.rerank_provider() == "local"


def test_plain_text_content_flattens_gemini_blocks() -> None:
    from src.rag import judge

    assert judge._plain_text_content("ok") == "ok"
    assert (
        judge._plain_text_content(
            [{"type": "text", "text": "A"}, {"type": "text", "text": "B"}]
        )
        == "AB"
    )
    assert judge._plain_text_content([]) == ""


def test_judge_token_caps_fit_free_tier() -> None:
    from src.rag import judge

    assert 0 < judge.GROQ_JUDGE_MAX_TOKENS <= 1000
    assert judge.GROQ_JUDGE_MAX_TOKENS <= config.GROQ_MAX_COMPLETION_TOKENS


def test_cohere_rerank_batches_large_pools(monkeypatch) -> None:
    from src.rag import rerank

    calls: list[int] = []

    class DummyClient:
        def rerank(self, **kwargs):
            documents = kwargs["documents"]
            calls.append(len(documents))
            top = kwargs["top_n"]
            results = [
                SimpleNamespace(index=index, relevance_score=1.0 - index / 1000)
                for index in range(top)
            ]
            return SimpleNamespace(results=results)

    monkeypatch.setattr(rerank.config, "RERANK_PROVIDER", "cohere")
    monkeypatch.setattr(rerank.config, "COHERE_API_KEY", "co-key")
    monkeypatch.setattr(rerank, "_cohere_client", lambda: DummyClient())

    ranked = rerank.rerank("q", [f"doc {index}" for index in range(150)], 5)
    assert calls == [100, 50]
    assert len(ranked) == 5
    assert all(0 <= index < 150 for index, _ in ranked)
    assert ranked[0] == (0, 1.0)


def test_rerank_off_keeps_semantic_order(monkeypatch) -> None:
    from src.rag import retrieval

    monkeypatch.setattr(retrieval.config, "RERANK_PROVIDER", "off")
    cases = [
        {"study_id": "CXR1", "findings": "first", "impression": ""},
        {"study_id": "CXR2", "findings": "second", "impression": ""},
    ]
    ordered = retrieval._apply_rerank(cases, "anything", 1)
    assert [case["study_id"] for case in ordered] == ["CXR1"]


def test_text_arm_rerank_text_omits_labels() -> None:
    from src.rag import retrieval

    case = {
        "study_id": "CXR1",
        "labels": ["cardiomegaly"],
        "findings": "Heart size is upper normal.",
        "impression": "No acute disease.",
    }
    assert "cardiomegaly" in retrieval._report_text(case)
    assert "cardiomegaly" not in retrieval._report_text(case, include_labels=False)