"""``ask()`` - the end-to-end grounded QA pipeline.

Refusal is decided in code, statistics are computed in code, generation is
grounded in the retrieved evidence only, and every answer is verified before it
is returned.  Every call is appended to ``logs/rag.jsonl``.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from src.rag import config
from src.rag.confidence import score_confidence
from src.rag.context import SECTION_TITLES, build_context, corpus_line
from src.rag.corpus import RagCorpus, get_corpus
from src.rag.generate import (
    generate_llm,
    generate_template,
    llm_available,
    missing_llm_reason,
)
from src.rag.retrieval import best_text_score, image_search, text_search
from src.rag.stats import SectionStats, build_ledgers, section_stats
from src.rag.verify import verify_answer

ANSWERABLE = "answered"
REFUSED = "refused"
RETRIEVAL_ONLY = "retrieval_only"

REFUSAL_UNSAFE = "unsafe_question"
REFUSAL_WEAK = "weak_retrieval"
REFUSAL_NO_EVIDENCE = "no_evidence"
REFUSAL_VERIFICATION = "verification_failed"

UNSAFE_MESSAGE = (
    "This system cannot answer questions about diagnosis, treatment, prognosis "
    "or advice for a patient. It only retrieves similar past cases."
)


def _public_case(case: dict) -> dict:
    return {
        "study_id": case["study_id"],
        "score": round(float(case["score"]), 6),
        "rerank_score": case.get("rerank_score"),
        "section": case["section"],
        "labels": list(case.get("labels") or []),
        "fold": case.get("fold"),
        "findings": case.get("findings", ""),
        "impression": case.get("impression", ""),
        "images": [
            {"image_id": image["image_id"], "view": image["view"]}
            for image in case.get("images") or []
        ],
    }


def _section_payload(
    sections: dict[str, list[dict]], stats: list[SectionStats]
) -> list[dict]:
    payload = []
    for section in ("image", "text"):
        cases = sections.get(section) or []
        if not cases:
            continue
        section_stats = next(item for item in stats if item.section == section)
        payload.append(
            {
                "section": section,
                "title": SECTION_TITLES[section],
                "n_cases": len(cases),
                "cases": [_public_case(case) for case in cases],
                "stats": section_stats.to_dict(),
            }
        )
    return payload


def _log(record: dict) -> None:
    try:
        config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
        with config.RAG_LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        # Logging must never break an answer.
        pass


def _base_result(question: str, corpus: RagCorpus) -> dict:
    return {
        "question": question,
        "status": REFUSED,
        "refusal_reason": None,
        "message": "",
        "answer": None,
        "citations": [],
        "sections": [],
        "stats": [],
        "verification": None,
        "generator": None,
        "llm_fallback_from": None,
        "confidence": None,
        "query": {"study_id": None, "n_images": 0, "arms": []},
        "corpus": {
            "n_studies": corpus.n_studies,
            "studies_total": corpus.studies_total,
            "studies_without_images": corpus.studies_without_images,
            "summary": corpus_line(corpus),
        },
    }


def ask(
    question: str,
    *,
    image_paths: list[Path] | None = None,
    study_id: str | None = None,
    allow_template_fallback: bool = False,
    compute_confidence: bool = True,
) -> dict:
    """Answer ``question`` from retrieved similar cases.

    ``allow_template_fallback`` is used only by offline evaluation so the
    verifier and metrics can run without an LLM key; the demo keeps it False
    and returns retrieval-only evidence instead.  ``compute_confidence`` can be
    turned off by offline RAGAS evaluation, which scores the answer itself.
    """
    question = (question or "").strip()
    if not question:
        raise ValueError("question must not be empty")

    corpus = get_corpus()
    result = _base_result(question, corpus)

    if config.UNSAFE_RE.search(question):
        result.update(
            status=REFUSED,
            refusal_reason=REFUSAL_UNSAFE,
            message=UNSAFE_MESSAGE,
        )
        _log({"timestamp": datetime.now(timezone.utc).isoformat(), **_log_view(result)})
        return result

    upload_paths = [Path(path) for path in image_paths] if image_paths else None
    study = study_id.strip().upper() if study_id and study_id.strip() else None

    image_cases: list[dict] = []
    text_cases: list[dict] = []
    if study or upload_paths:
        image_cases = image_search(
            study_id=study, image_paths=upload_paths, question=question
        )
        result["query"]["arms"].append("image")
    text_cases = text_search(question)
    result["query"]["arms"].append("text")
    result["query"]["study_id"] = study
    result["query"]["n_images"] = len(upload_paths or [])

    sections: dict[str, list[dict]] = {}
    if image_cases:
        sections["image"] = image_cases
    if text_cases:
        sections["text"] = text_cases

    if not sections:
        result.update(
            status=REFUSED,
            refusal_reason=REFUSAL_NO_EVIDENCE,
            message="No similar cases were retrieved, so the question cannot be answered.",
        )
        _log({"timestamp": datetime.now(timezone.utc).isoformat(), **_log_view(result)})
        return result

    stats = [section_stats(name, cases, corpus) for name, cases in sections.items()]
    result["sections"] = _section_payload(sections, stats)
    result["stats"] = [item.to_dict() for item in stats]

    best = best_text_score(text_cases)
    weak_similarity = best is None or best < config.WEAK_TEXT_THRESHOLD
    has_anchor = bool(config.CLINICAL_ANCHOR_RE.search(question))
    if "image" not in sections and (weak_similarity or not has_anchor):
        detail = (
            f"best similarity {best if best is not None else 0.0:.3f} "
            f"threshold {config.WEAK_TEXT_THRESHOLD:.2f}"
        )
        if not has_anchor:
            detail = "the question does not reference a chest X-ray finding"
        result.update(
            status=REFUSED,
            refusal_reason=REFUSAL_WEAK,
            message=(
                "The question does not match the retrieved reports closely "
                f"enough to answer ({detail}) and no image or study was given, "
                "so there is no evidence to answer from."
            ),
        )
        _log({"timestamp": datetime.now(timezone.utc).isoformat(), **_log_view(result)})
        return result

    if not llm_available() and not allow_template_fallback:
        result.update(
            status=RETRIEVAL_ONLY,
            message=missing_llm_reason(),
        )
        _log({"timestamp": datetime.now(timezone.utc).isoformat(), **_log_view(result)})
        return result

    context_text = build_context(sections, stats)
    if llm_available():
        try:
            answer_text, provider, fallback_from = generate_llm(
                question, context_text
            )
        except Exception as exc:  # noqa: BLE001 - degrade to retrieval-only evidence
            result.update(
                status=RETRIEVAL_ONLY,
                message=(
                    f"LLM call failed ({exc}); retrieved evidence and computed "
                    "stats are shown below."
                ),
            )
            _log(
                {"timestamp": datetime.now(timezone.utc).isoformat(), **_log_view(result)}
            )
            return result
        result["generator"] = provider
        result["llm_fallback_from"] = fallback_from
    else:
        answer_text = generate_template(question, sections, stats, corpus)
        result["generator"] = "template-fallback"

    allowed_ids = {case["study_id"] for case in image_cases + text_cases}
    image_ledger, text_ledger, shared_ledger = build_ledgers(stats, corpus)
    verification = verify_answer(
        answer_text,
        allowed_ids=allowed_ids,
        image_ledger=image_ledger,
        text_ledger=text_ledger,
        shared_ledger=shared_ledger,
        has_image_arm="image" in sections,
        corpus=corpus,
    )
    result["verification"] = verification.to_dict()
    result["citations"] = verification.citations

    if not verification.answer:
        result.update(
            status=REFUSED,
            refusal_reason=REFUSAL_VERIFICATION,
            message=(
                "The generated answer did not pass citation and numeric "
                "verification, so it was withheld. Retrieved evidence and stats "
                "are shown below."
            ),
        )
    else:
        result.update(
            status=ANSWERABLE,
            refusal_reason=None,
            message="",
            answer=verification.answer,
        )
        result["confidence"] = (
            score_confidence(
                question,
                verification.answer,
                sections,
                verification,
                provider=result.get("generator"),
                stats=stats,
            )
            if compute_confidence
            else {"score": None, "method": "disabled"}
        )

    _log({"timestamp": datetime.now(timezone.utc).isoformat(), **_log_view(result)})
    return result


def _log_view(result: dict) -> dict:
    """Compact, PII-free view of one ask() result for logs/rag.jsonl."""
    retrieved = {
        section["section"]: [case["study_id"] for case in section["cases"]]
        for section in result.get("sections", [])
    }
    return {
        "question": result["question"],
        "status": result["status"],
        "refusal_reason": result["refusal_reason"],
        "query": result["query"],
        "retrieved_ids": retrieved,
        "n_text_cases": len(retrieved.get("text", [])),
        "n_image_cases": len(retrieved.get("image", [])),
        "answer": result.get("answer"),
        "citations": result.get("citations", []),
        "verification": result.get("verification"),
        "generator": result.get("generator"),
        "llm_fallback_from": result.get("llm_fallback_from"),
        "confidence": result.get("confidence"),
    }