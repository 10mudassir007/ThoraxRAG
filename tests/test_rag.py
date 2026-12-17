"""Unit tests for the RAG guardrails (no Qdrant or model needed)."""

from __future__ import annotations

import sys
from types import SimpleNamespace

from src.rag import config, generate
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
        def __init__(self, api_key, **kwargs):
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
        def __init__(self, api_key, **kwargs):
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


def test_confidence_default_is_heuristic_and_env_switchable(monkeypatch) -> None:
    import importlib

    from src.rag import config as course_config

    monkeypatch.delenv("RAG_CONFIDENCE_MODE", raising=False)
    reloaded = importlib.reload(course_config)
    try:
        assert reloaded.RAG_CONFIDENCE_MODE == "heuristic"
        monkeypatch.setenv("RAG_CONFIDENCE_MODE", "ragas")
        assert importlib.reload(course_config).RAG_CONFIDENCE_MODE == "ragas"
    finally:
        monkeypatch.delenv("RAG_CONFIDENCE_MODE", raising=False)
        importlib.reload(course_config)


def _confidence_sections() -> dict[str, list[dict]]:
    return {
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


def test_heuristic_mode_skips_background_job(monkeypatch) -> None:
    from src.rag import confidence

    monkeypatch.setattr(confidence.config, "RAG_CONFIDENCE_MODE", "heuristic")
    monkeypatch.setattr(confidence.config, "RAG_CONFIDENCE_ASYNC", True)
    submitted: list[object] = []
    monkeypatch.setattr(
        confidence.jobs, "submit", lambda fn: submitted.append(fn) or "job"
    )
    verification = _verify("One of 10 cases shows cardiomegaly [CXR1].")
    result = confidence.score_confidence(
        "Do similar cases show cardiomegaly?",
        "One of 10 cases shows cardiomegaly [CXR1].",
        _confidence_sections(),
        verification,
    )
    assert result is not None
    assert result["method"] == "heuristic"
    assert "job_id" not in result
    assert submitted == []


def test_async_ragas_confidence_returns_pending_then_completes(monkeypatch) -> None:
    import time

    from src.rag import confidence, jobs

    monkeypatch.setattr(confidence.config, "RAG_CONFIDENCE_MODE", "ragas")
    monkeypatch.setattr(confidence.config, "RAG_CONFIDENCE_ASYNC", True)
    monkeypatch.setattr(confidence, "llm_available", lambda: True)
    monkeypatch.setattr(
        confidence,
        "ragas_confidence",
        lambda *args, **kwargs: {
            "score": 0.5,
            "method": "ragas",
            "components": {"faithfulness": 0.5},
        },
    )
    monkeypatch.setattr(confidence, "_log_confidence_job", lambda *args: None)

    verification = _verify("One of 10 cases shows cardiomegaly [CXR1].")
    pending = confidence.score_confidence(
        "Do similar cases show cardiomegaly?",
        "One of 10 cases shows cardiomegaly [CXR1].",
        _confidence_sections(),
        verification,
    )
    assert pending is not None
    assert pending["status"] == "pending"
    assert pending["score"] is None
    job_id = pending["job_id"]

    deadline = time.time() + 5
    job = None
    while time.time() < deadline:
        job = jobs.get(job_id)
        assert job is not None
        if job["status"] != "pending":
            break
        time.sleep(0.01)
    assert job is not None
    assert job["status"] == "done"
    assert job["confidence"]["score"] == 0.5
    assert job["confidence"]["heuristic"] == pending["heuristic"]


def test_ragas_confidence_can_run_inline(monkeypatch) -> None:
    from src.rag import confidence

    monkeypatch.setattr(confidence.config, "RAG_CONFIDENCE_MODE", "ragas")
    monkeypatch.setattr(confidence.config, "RAG_CONFIDENCE_ASYNC", False)
    monkeypatch.setattr(confidence, "llm_available", lambda: True)
    monkeypatch.setattr(
        confidence,
        "ragas_confidence",
        lambda *args, **kwargs: {
            "score": 0.7,
            "method": "ragas",
            "components": {"faithfulness": 0.7},
        },
    )
    verification = _verify("One of 10 cases shows cardiomegaly [CXR1].")
    result = confidence.score_confidence(
        "Do similar cases show cardiomegaly?",
        "One of 10 cases shows cardiomegaly [CXR1].",
        _confidence_sections(),
        verification,
    )
    assert result is not None
    assert result["score"] == 0.7
    assert "job_id" not in result


def test_background_job_records_failure() -> None:
    import time

    from src.rag import jobs

    def boom(_job_id: str) -> dict[str, object]:
        raise RuntimeError("judge unavailable")

    job_id = jobs.submit(boom)
    deadline = time.time() + 5
    job = None
    while time.time() < deadline:
        job = jobs.get(job_id)
        assert job is not None
        if job["status"] != "pending":
            break
        time.sleep(0.01)
    assert job is not None
    assert job["status"] == "error"
    assert "judge unavailable" in str(job["error"])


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


def _stream_events(monkeypatch, chunks: list[str]) -> list[dict]:
    """Run ``ask_stream`` with retrieval, the LLM and confidence stubbed out."""
    from src.rag import pipeline

    def fake_prepare(question: str, **_kwargs) -> pipeline._Prepared:
        result = pipeline._base_result(question, CORPUS)
        return pipeline._Prepared(result, {}, [], False)

    # ask_stream loads the corpus before preparing the query; stub it so the
    # streaming contract is tested without the gitignored IU X-Ray data.
    monkeypatch.setattr(pipeline, "get_corpus", lambda: CORPUS)
    monkeypatch.setattr(pipeline, "_prepare", fake_prepare)
    monkeypatch.setattr(
        pipeline, "start_llm_stream", lambda _q, _c: ("gemini", None, iter(chunks))
    )
    monkeypatch.setattr(pipeline, "_verifier", lambda _s, _st, _c: _verify)
    monkeypatch.setattr(
        pipeline, "score_confidence", lambda *a, **k: {"score": 0.0, "method": "test"}
    )
    return list(pipeline.ask_stream("Do similar cases show cardiomegaly?"))


def test_complete_sentence_cut_ignores_decimal_points() -> None:
    from src.rag.pipeline import _complete_sentence_cut

    assert _complete_sentence_cut("no terminator yet") is None
    assert _complete_sentence_cut("Total 21.6% of cases.") is None
    text = "Total 21.6% of cases. Next"
    assert text[_complete_sentence_cut(text):] == " Next"


def test_ask_stream_tokens_reproduce_the_final_answer(monkeypatch) -> None:
    chunks = [
        "Cases showing cardiomegaly ",
        "include [CXR1]. ",
        "Another case ",
        "is [CXR2].",
    ]
    events = _stream_events(monkeypatch, chunks)

    assert events[0]["type"] == "sections"
    assert events[1]["type"] == "start"
    assert events[-1]["type"] == "final"
    assert events[-1]["result"]["status"] == "answered"

    tokens = "".join(event["text"] for event in events if event["type"] == "token")
    assert tokens == events[-1]["result"]["answer"]
    assert tokens == "Cases showing cardiomegaly include [CXR1]. Another case is [CXR2]."


def test_ask_stream_never_emits_a_dropped_sentence(monkeypatch) -> None:
    chunks = [
        "Good case [CXR1]. ",
        "Bad 7 of 10 cases [CXR1]. ",
        "Also fine [CXR2].",
    ]
    events = _stream_events(monkeypatch, chunks)

    tokens = "".join(event["text"] for event in events if event["type"] == "token")
    assert "Bad 7 of 10" not in tokens
    assert tokens == events[-1]["result"]["answer"]
    assert events[-1]["result"]["answer"] == "Good case [CXR1]. Also fine [CXR2]."


def test_unsafe_output_advice_is_dropped() -> None:
    result = _verify("You should take aspirin daily [CXR1].")
    assert result.answer == ""
    assert result.status == "insufficient_evidence"
    assert any("unsafe content" in issue for issue in result.issues)


def test_unsafe_output_patient_attribution_is_dropped() -> None:
    result = _verify("The patient has cardiomegaly [CXR1].")
    assert result.answer == ""


def test_unsafe_output_allows_negated_disclaimer() -> None:
    result = _verify("This is not your X-ray [CXR1].")
    assert result.answer == "This is not your X-ray [CXR1]."


def test_citations_come_only_from_kept_text() -> None:
    result = _verify(
        "Cases show cardiomegaly [CXR1]. You should take aspirin [CXR2]."
    )
    assert result.answer == "Cases show cardiomegaly [CXR1]."
    assert result.citations == ["CXR1"]


def test_integer_counts_must_match_exactly() -> None:
    from src.rag.stats import NumberLedger

    ledger = NumberLedger({1.0, 2.0, 10.0})
    assert ledger.allows(10.0)
    assert not ledger.allows(10.05)  # no tolerance on integer claims
    assert not ledger.allows(7.0)


def _scoped_corpus():
    from src.rag.corpus import RagCorpus

    return RagCorpus(
        studies={},
        label_names=("alpha_label", "beta_label"),
        base_counts={"alpha_label": 4, "beta_label": 9},
        n_studies=100,
        studies_total=100,
        studies_without_images=0,
    )


def test_label_scoped_numbers_reject_other_labels_count() -> None:
    from src.rag.stats import build_label_ledgers, build_ledgers, section_stats
    from src.rag.verify import verify_answer

    corpus = _scoped_corpus()
    cases = [{"study_id": f"CXR{index}", "labels": ["beta_label"]} for index in range(7)]
    cases += [{"study_id": f"CXR1{index}", "labels": ["alpha_label"]} for index in range(3)]
    stats = [section_stats("image", cases, corpus)]
    image_ledger, text_ledger, shared = build_ledgers(stats, corpus)
    label_values = build_label_ledgers(stats, corpus)
    sentence = "7 of 10 report-matched cases mention alpha label [CXR10]."

    unscoped = verify_answer(
        sentence,
        allowed_ids={case["study_id"] for case in cases},
        image_ledger=image_ledger,
        text_ledger=text_ledger,
        shared_ledger=shared,
        has_image_arm=True,
        corpus=corpus,
    )
    # Without scoping, 7 is beta's count, so the claim slips through.
    assert unscoped.answer == sentence

    scoped = verify_answer(
        sentence,
        allowed_ids={case["study_id"] for case in cases},
        image_ledger=image_ledger,
        text_ledger=text_ledger,
        shared_ledger=shared,
        has_image_arm=True,
        corpus=corpus,
        label_values=label_values,
    )
    assert scoped.answer == ""
    assert any("not in computed stats" in issue for issue in scoped.issues)


def test_confidence_pool_saturates(monkeypatch) -> None:
    import threading

    from src.rag import jobs

    monkeypatch.setattr(jobs, "_WORKERS", None)
    monkeypatch.setattr(jobs, "_JOBS", {})
    monkeypatch.setattr(jobs.config, "RAG_CONFIDENCE_MAX_WORKERS", 1)
    monkeypatch.setattr(jobs.config, "RAG_CONFIDENCE_MAX_JOBS", 1)
    release = threading.Event()

    def slow(_job_id: str) -> dict[str, object]:
        release.wait(timeout=5)
        return {}

    try:
        assert jobs.submit(slow) is not None
        assert jobs.submit(slow) is None  # pool full; caller falls back to heuristic
    finally:
        release.set()


def test_ask_stream_never_emits_unsafe_sentences(monkeypatch) -> None:
    chunks = [
        "Cases show atelectasis [CXR1]. ",
        "You should take aspirin. ",
        "No further claims [CXR2].",
    ]
    events = _stream_events(monkeypatch, chunks)

    tokens = "".join(event["text"] for event in events if event["type"] == "token")
    assert "aspirin" not in tokens
    assert tokens == events[-1]["result"]["answer"]


def test_template_answer_passes_scoped_verification() -> None:
    """The offline template answer keeps every number under the tightened rules."""
    from src.rag.generate import generate_template
    from src.rag.stats import build_label_ledgers, build_ledgers, section_stats
    from src.rag.verify import verify_answer

    sections = {
        "image": [
            {"study_id": "CXR1", "score": 0.9, "labels": ["cardiomegaly"]},
            {"study_id": "CXR2", "score": 0.8, "labels": ["atelectasis"]},
            {"study_id": "CXR3", "score": 0.7, "labels": []},
        ],
        "text": [
            {"study_id": "CXR1", "score": 0.5, "labels": ["cardiomegaly"]},
            {"study_id": "CXR4", "score": 0.4, "labels": ["atelectasis"]},
        ],
    }
    stats = [section_stats(name, cases, CORPUS) for name, cases in sections.items()]
    answer = generate_template(
        "Do similar cases show cardiomegaly?", sections, stats, CORPUS
    )
    image_ledger, text_ledger, shared = build_ledgers(stats, CORPUS)
    verification = verify_answer(
        answer,
        allowed_ids={"CXR1", "CXR2", "CXR3", "CXR4"},
        image_ledger=image_ledger,
        text_ledger=text_ledger,
        shared_ledger=shared,
        has_image_arm=True,
        corpus=CORPUS,
        label_values=build_label_ledgers(stats, CORPUS),
    )
    assert verification.dropped_sentences == []
    assert verification.numeric_claims > 0
    assert verification.numeric_ok == verification.numeric_claims
    assert verification.answer