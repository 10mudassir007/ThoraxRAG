"""``ask()`` - the end-to-end grounded QA pipeline.

Refusal is decided in code, statistics are computed in code, generation is
grounded in the retrieved evidence only, and every answer is verified before it
is returned.  Every call is appended to ``logs/rag.jsonl``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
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
    start_llm_stream,
)
from src.rag.retrieval import best_text_score, image_search, text_search
from src.rag.stats import (
    SectionStats,
    build_label_ledgers,
    build_ledgers,
    section_stats,
)
from src.rag.verify import verify_answer
from src.trace import current_request_id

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


def _log(record: dict, request_id: str | None = None) -> None:
    """Append one answer record; the request id links it to the access log."""
    record.setdefault("request_id", request_id or current_request_id())
    try:
        config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
        with config.RAG_LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        # Logging must never break an answer.
        pass


def _hash16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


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


@dataclass
class _Prepared:
    """Retrieval outcome shared by the blocking and streaming paths."""

    result: dict
    sections: dict[str, list[dict]]
    stats: list[SectionStats]
    done: bool


def _prepare(
    question: str,
    *,
    image_paths: list[Path] | None,
    study_id: str | None,
    allow_template_fallback: bool,
) -> _Prepared:
    """Run guard checks and retrieval; ``done`` means ``result`` is final."""
    corpus = get_corpus()
    result = _base_result(question, corpus)

    if config.UNSAFE_RE.search(question):
        result.update(
            status=REFUSED,
            refusal_reason=REFUSAL_UNSAFE,
            message=UNSAFE_MESSAGE,
        )
        return _Prepared(result, {}, [], True)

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
        return _Prepared(result, {}, [], True)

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
        return _Prepared(result, sections, stats, True)

    if not llm_available() and not allow_template_fallback:
        result.update(status=RETRIEVAL_ONLY, message=missing_llm_reason())
        return _Prepared(result, sections, stats, True)

    return _Prepared(result, sections, stats, False)


def _verification_inputs(
    sections: dict[str, list[dict]],
    stats: list[SectionStats],
    corpus: RagCorpus,
):
    image_cases = sections.get("image") or []
    text_cases = sections.get("text") or []
    allowed_ids = {case["study_id"] for case in image_cases + text_cases}
    image_ledger, text_ledger, shared_ledger = build_ledgers(stats, corpus)
    return allowed_ids, image_ledger, text_ledger, shared_ledger, bool(image_cases)


def _verifier(sections: dict[str, list[dict]], stats: list[SectionStats], corpus: RagCorpus):
    """Build a verifier closed over one retrieval's evidence.

    The ledgers are computed once so both the blocking path and the streaming
    path can verify many times (once per sentence) without recomputing them.
    """
    allowed_ids, image_ledger, text_ledger, shared_ledger, has_image = (
        _verification_inputs(sections, stats, corpus)
    )
    label_values = build_label_ledgers(stats, corpus)

    def verify(answer_text: str):
        return verify_answer(
            answer_text,
            allowed_ids=allowed_ids,
            image_ledger=image_ledger,
            text_ledger=text_ledger,
            shared_ledger=shared_ledger,
            has_image_arm=has_image,
            corpus=corpus,
            label_values=label_values,
        )

    return verify


def _verify_text(
    answer_text: str,
    sections: dict[str, list[dict]],
    stats: list[SectionStats],
    corpus: RagCorpus,
):
    return _verifier(sections, stats, corpus)(answer_text)


def _finish(
    result: dict,
    answer_text: str,
    sections: dict[str, list[dict]],
    stats: list[SectionStats],
    corpus: RagCorpus,
    *,
    compute_confidence: bool,
) -> dict:
    """Verify the generated text and attach confidence."""
    verification = _verify_text(answer_text, sections, stats, corpus)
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
                result["question"],
                verification.answer,
                sections,
                verification,
                provider=result.get("generator"),
                stats=stats,
            )
            if compute_confidence
            else {"score": None, "method": "disabled"}
        )
    return result


def ask(
    question: str,
    *,
    image_paths: list[Path] | None = None,
    study_id: str | None = None,
    allow_template_fallback: bool = False,
    compute_confidence: bool = True,
    request_id: str | None = None,
) -> dict:
    """Answer ``question`` from retrieved similar cases.

    ``allow_template_fallback`` is used only by offline evaluation so the
    verifier and metrics can run without an LLM key; the demo keeps it False
    and returns retrieval-only evidence instead.  ``compute_confidence`` can be
    turned off by offline RAGAS evaluation, which scores the answer itself.
    ``request_id`` links the answer record to the HTTP access log.
    """
    question = (question or "").strip()
    if not question:
        raise ValueError("question must not be empty")
    request_id = request_id or current_request_id()

    prepared = _prepare(
        question,
        image_paths=image_paths,
        study_id=study_id,
        allow_template_fallback=allow_template_fallback,
    )
    result = prepared.result
    if prepared.done:
        _log(
            {"timestamp": datetime.now(timezone.utc).isoformat(), **_log_view(result)},
            request_id=request_id,
        )
        return result

    context_text = build_context(prepared.sections, prepared.stats)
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
                {"timestamp": datetime.now(timezone.utc).isoformat(), **_log_view(result)},
                request_id=request_id,
            )
            return result
        result["generator"] = provider
        result["llm_fallback_from"] = fallback_from
    else:
        answer_text = generate_template(
            question, prepared.sections, prepared.stats, get_corpus()
        )
        result["generator"] = "template-fallback"

    _finish(
        result,
        answer_text,
        prepared.sections,
        prepared.stats,
        get_corpus(),
        compute_confidence=compute_confidence,
    )

    _log(
        {"timestamp": datetime.now(timezone.utc).isoformat(), **_log_view(result)},
        request_id=request_id,
    )
    return result


def ask_stream(
    question: str,
    *,
    image_paths: list[Path] | None = None,
    study_id: str | None = None,
    compute_confidence: bool = True,
    request_id: str | None = None,
) -> Iterator[dict]:
    """Stream a grounded answer as verified sentence chunks.

    Events: ``sections`` (retrieval finished, same payload as ``ask``),
    ``start`` (provider chosen), ``token`` (newly verified text; concatenating
    every token reproduces ``final``'s ``result["answer"]``), then ``final``
    (the same payload as ``ask``).  Sentences are verified before they are
    emitted, so a sentence the verifier drops is never shown.
    """
    question = (question or "").strip()
    if not question:
        raise ValueError("question must not be empty")
    request_id = request_id or current_request_id()

    prepared = _prepare(
        question,
        image_paths=image_paths,
        study_id=study_id,
        allow_template_fallback=False,
    )
    result = prepared.result
    if prepared.done:
        _log(
            {"timestamp": datetime.now(timezone.utc).isoformat(), **_log_view(result)},
            request_id=request_id,
        )
        yield {"type": "final", "result": result}
        return

    sections = prepared.sections
    stats = prepared.stats
    corpus = get_corpus()
    yield {
        "type": "sections",
        "query": result["query"],
        "corpus": result["corpus"],
        "sections": result["sections"],
        "stats": result["stats"],
    }

    context_text = build_context(sections, stats)
    try:
        provider, fallback_from, chunks = start_llm_stream(question, context_text)
    except Exception as exc:  # noqa: BLE001 - degrade to retrieval-only evidence
        result.update(
            status=RETRIEVAL_ONLY,
            message=(
                f"LLM call failed ({exc}); retrieved evidence and computed "
                "stats are shown below."
            ),
        )
        _log(
            {"timestamp": datetime.now(timezone.utc).isoformat(), **_log_view(result)},
            request_id=request_id,
        )
        yield {"type": "final", "result": result}
        return

    result["generator"] = provider
    result["llm_fallback_from"] = fallback_from
    yield {"type": "start", "generator": provider, "fallback_from": fallback_from}

    verify = _verifier(sections, stats, corpus)
    raw = ""
    buffer = ""
    kept: list[str] = []
    emitted = ""
    stream_error: Exception | None = None
    try:
        for chunk in chunks:
            raw += chunk
            buffer += chunk
            # Emit each sentence as soon as it is complete, using the same
            # sentence rule as the verifier so the streamed text is exactly the
            # verified sentence order (a dropped sentence is never shown).
            while True:
                cut = _complete_sentence_cut(buffer)
                if cut is None:
                    break
                sentence, buffer = buffer[:cut], buffer[cut:]
                verified = verify(sentence).answer
                if not verified:
                    continue
                kept.append(verified)
                text = " ".join(kept)
                if len(text) > len(emitted):
                    yield {"type": "token", "text": text[len(emitted):]}
                    emitted = text
    except Exception as exc:  # noqa: BLE001 - keep any already-verified text
        stream_error = exc

    _finish(
        result,
        raw,
        sections,
        stats,
        corpus,
        compute_confidence=compute_confidence,
    )
    if stream_error is not None and not result.get("answer"):
        result.update(
            status=RETRIEVAL_ONLY,
            message=(
                f"LLM stream failed ({stream_error}); retrieved evidence and "
                "computed stats are shown below."
            ),
        )

    # The final sentence has no trailing whitespace, so it never streamed above.
    # Emit any remaining verified tail; the final event always carries the
    # authoritative, fully verified answer.
    answer = result.get("answer") or ""
    if answer.startswith(emitted) and len(answer) > len(emitted):
        yield {"type": "token", "text": answer[len(emitted):]}

    _log(
        {"timestamp": datetime.now(timezone.utc).isoformat(), **_log_view(result)},
        request_id=request_id,
    )
    yield {"type": "final", "result": result}


def _complete_sentence_cut(text: str) -> int | None:
    """Index just past the first complete sentence, or ``None``.

    Mirrors ``src.rag.verify._sentences``, which splits on a terminator followed
    by whitespace, so a sentence is complete only once the next character is
    whitespace.  A ``.`` inside a number ("21.6%") is therefore never a boundary,
    and the small tail held back until the stream ends is the final sentence.
    """
    for index, char in enumerate(text):
        if char in ".!?" and index + 1 < len(text) and text[index + 1].isspace():
            return index + 1
    return None


def _log_view(result: dict) -> dict:
    """Compact answer-log view for logs/rag.jsonl.

    A free-text question can contain patient information, so the raw question and
    answer are omitted by default and only a short question hash is kept for
    correlation.  Set ``RAG_LOG_CONTENT=true`` to store the full text.
    """
    retrieved = {
        section["section"]: [case["study_id"] for case in section["cases"]]
        for section in result.get("sections", [])
    }
    question = str(result.get("question", ""))
    answer = result.get("answer")
    view = {
        "question_sha256": _hash16(question),
        "answer_sha256": _hash16(answer) if answer else None,
        "status": result["status"],
        "refusal_reason": result["refusal_reason"],
        "query": result["query"],
        "retrieved_ids": retrieved,
        "n_text_cases": len(retrieved.get("text", [])),
        "n_image_cases": len(retrieved.get("image", [])),
        "citations": result.get("citations", []),
        "verification": result.get("verification"),
        "generator": result.get("generator"),
        "llm_fallback_from": result.get("llm_fallback_from"),
        "confidence": result.get("confidence"),
    }
    if config.RAG_LOG_CONTENT:
        view["question"] = question
        view["answer"] = result.get("answer")
    return view