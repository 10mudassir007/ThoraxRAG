"""Per-answer confidence scores.

The preferred score is RAGAS ``faithfulness`` + ``answer_relevancy`` on the
answer and the same evidence the generator saw (retrieved cases and computed
stats).  If RAGAS or an LLM is unavailable (or the judge call fails), a
deterministic heuristic from the verifier and retrieval scores is returned
instead, so every answered response still carries a score.
"""

from __future__ import annotations

from src.rag import config
from src.rag.context import stats_contexts
from src.rag.generate import llm_available
from src.rag.stats import SectionStats
from src.rag.verify import VerifyResult


def case_contexts(
    sections: dict[str, list[dict]],
    stats: list[SectionStats] | None = None,
) -> list[str]:
    """Retrieved evidence handed to RAGAS (stats + labels + reports)."""
    contexts: list[str] = list(stats_contexts(stats or []))
    for section in ("image", "text"):
        for case in sections.get(section) or []:
            labels = ", ".join(case.get("labels") or []) or "(none)"
            findings = " ".join(str(case.get("findings", "")).split())
            impression = " ".join(str(case.get("impression", "")).split())
            contexts.append(
                f"[{case['study_id']}] labels: {labels}\n"
                f"FINDINGS: {findings}\nIMPRESSION: {impression}"
            )
    return contexts


def _retrieval_strength(sections: dict[str, list[dict]]) -> float:
    scores = [
        float(case["score"])
        for section in ("image", "text")
        for case in sections.get(section) or []
    ]
    if not scores:
        return 0.0
    mean = sum(scores) / len(scores)
    return max(0.0, min(1.0, (mean - 0.3) / 0.6))


def heuristic_confidence(
    verification: VerifyResult | None, sections: dict[str, list[dict]]
) -> dict[str, object]:
    """Deterministic confidence from verification and retrieval signals."""
    citation = verification.citation_validity if verification else 0.0
    unsupported = verification.unsupported_sentence_rate if verification else 1.0
    numeric = (
        verification.numeric_ok / verification.numeric_claims
        if verification and verification.numeric_claims
        else 1.0
    )
    retrieval = _retrieval_strength(sections)
    score = (
        0.35 * citation
        + 0.25 * (1.0 - unsupported)
        + 0.20 * numeric
        + 0.20 * retrieval
    )
    return {
        "score": round(max(0.0, min(1.0, score)), 4),
        "method": "heuristic",
        "components": {
            "citation_validity": round(citation, 4),
            "supported_sentences": round(1.0 - unsupported, 4),
            "numeric_accuracy": round(numeric, 4),
            "retrieval_strength": round(retrieval, 4),
        },
    }


def ragas_confidence(
    question: str,
    answer: str,
    sections: dict[str, list[dict]],
    provider: str | None = None,
    stats: list[SectionStats] | None = None,
) -> dict[str, object]:
    """RAGAS faithfulness + answer relevancy for one answer."""
    import warnings

    import pandas as pd
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.embeddings.base import LangchainEmbeddingsWrapper
    from ragas.llms.base import LangchainLLMWrapper
    from ragas.metrics import answer_relevancy, faithfulness

    from src.rag.embeddings import BiomedClipEmbeddings
    from src.rag.judge import make_judge

    warnings.filterwarnings("ignore", category=DeprecationWarning)
    contexts = case_contexts(sections, stats)[:20] or ["(no retrieved context)"]
    answer_relevancy.strictness = 1  # one generated question is enough
    sample = SingleTurnSample(
        user_input=question,
        response=answer,
        retrieved_contexts=contexts,
    )
    result = evaluate(
        EvaluationDataset(samples=[sample]),
        metrics=[faithfulness, answer_relevancy],
        llm=LangchainLLMWrapper(make_judge(provider)),
        embeddings=LangchainEmbeddingsWrapper(BiomedClipEmbeddings()),
        raise_exceptions=False,
        show_progress=False,
    )
    frame = result.to_pandas()
    components: dict[str, float] = {}
    for name in ("faithfulness", "answer_relevancy"):
        if name in frame.columns:
            value = frame[name].iloc[0]
            if pd.notna(value):
                components[name] = round(float(value), 4)
    if not components:
        raise RuntimeError("RAGAS returned no scores")
    score = sum(components.values()) / len(components)
    return {
        "score": round(max(0.0, min(1.0, score)), 4),
        "method": "ragas",
        "components": components,
    }


def score_confidence(
    question: str,
    answer: str,
    sections: dict[str, list[dict]],
    verification: VerifyResult | None,
    provider: str | None = None,
    stats: list[SectionStats] | None = None,
) -> dict[str, object] | None:
    """Return a confidence object, or None when confidence is disabled."""
    heuristic = heuristic_confidence(verification, sections)
    mode = config.RAG_CONFIDENCE_MODE
    if mode == "off":
        return None
    if mode == "heuristic" or not llm_available() or not answer:
        return heuristic
    try:
        ragas = ragas_confidence(
            question, answer, sections, provider=provider, stats=stats
        )
        ragas["heuristic"] = heuristic["score"]
        return ragas
    except Exception as exc:  # noqa: BLE001 - confidence must never break an answer
        heuristic["fallback_reason"] = f"RAGAS unavailable: {exc}"
        return heuristic