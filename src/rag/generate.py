"""Answer generation.

The production path calls Gemini.  ``GEMINI_MODEL`` is required and there is no
hardcoded fallback model.  When the key or model is missing the pipeline returns
retrieval-only evidence; ``rag_eval`` may opt into the deterministic extractive
generator below so the verifier and metrics can still be exercised offline.
"""

from __future__ import annotations

from src.rag import config
from src.rag.context import SECTION_TITLES, build_prompt
from src.rag.corpus import RagCorpus
from src.rag.stats import SectionStats


def gemini_available() -> bool:
    return bool(config.GEMINI_API_KEY and config.GEMINI_MODEL)


def missing_gemini_reason() -> str:
    missing = []
    if not config.GEMINI_API_KEY:
        missing.append("GEMINI_API_KEY")
    if not config.GEMINI_MODEL:
        missing.append("GEMINI_MODEL")
    return (
        "Generation is disabled because "
        + " and ".join(missing)
        + " is not set. Retrieved evidence and computed stats are shown below."
    )


def generate_gemini(question: str, context_text: str) -> str:
    """Call Gemini with the grounded prompt.  Model name comes from env."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=config.GEMINI_API_KEY)
    response = client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=build_prompt(question, context_text),
        config=types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=700,
        ),
    )
    text = (response.text or "").strip()
    if not text:
        raise RuntimeError("Gemini returned an empty response")
    return text


_LABEL_IN_QUESTION_RE = None  # reserved for a future fuzzy matcher


def label_in_question(question: str, corpus: RagCorpus) -> str | None:
    """Return a tracked label mentioned in the question (space form)."""
    lowered = question.lower().replace("_", " ")
    for label in corpus.label_names:
        pretty = label.replace("_", " ")
        if pretty in lowered:
            return label
    return None


def _cites(cases: list[dict], label: str) -> str:
    ids = [case["study_id"] for case in cases if label in (case.get("labels") or [])]
    return "".join(f"[{study_id}]" for study_id in ids[:4])


def _cites_all(cases: list[dict], limit: int = 4) -> str:
    return "".join(f"[{case['study_id']}]" for case in cases[:limit])


def generate_template(
    question: str,
    sections: dict[str, list[dict]],
    stats: list[SectionStats],
    corpus: RagCorpus,
) -> str:
    """Deterministic extractive answer used only for offline evaluation.

    It writes sentences directly from the computed stats, with case citations.
    It is intentionally simple; it exists so ``rag_eval`` can measure the
    verifier / grounding logic when no Gemini key is configured.
    """
    by_section = {item.section: item for item in stats}
    label = label_in_question(question, corpus)
    image_cases = sections.get("image") or []
    text_cases = sections.get("text") or []
    sentences: list[str] = []

    if image_cases and label:
        image_stats = by_section["image"]
        row = next((item for item in image_stats.rows if item.label == label), None)
        if row is not None:
            citations = _cites(image_cases, label)
            if row.count == 0:
                citations = _cites_all(image_cases)
                sentences.append(
                    f"None of the {image_stats.n_cases} cases visually similar to this "
                    f"study carry {label.replace('_', ' ')}; the corpus base rate "
                    f"is {row.base_rate * 100:.1f}% {citations}."
                )
            else:
                sentences.append(
                    f"{row.count} of the {image_stats.n_cases} cases visually similar to "
                    f"this study carry {label.replace('_', ' ')} "
                    f"({row.fraction * 100:.1f}%), against a corpus base rate of "
                    f"{row.base_rate * 100:.1f}% {citations}."
                )
    elif image_cases and not label:
        image_stats = by_section["image"]
        top = [item for item in image_stats.rows if item.count][:2]
        parts = ", ".join(
            f"{item.label.replace('_', ' ')} in {item.count}/{image_stats.n_cases}"
            for item in top
        )
        sentences.append(
            f"Among the {image_stats.n_cases} cases visually similar to this "
            f"study, the most frequent findings are {parts} "
            f"{_cites(image_cases, top[0].label) if top else ''}."
        )

    if text_cases and label:
        text_stats = by_section["text"]
        row = next((item for item in text_stats.rows if item.label == label), None)
        if row is not None:
            citations = _cites(text_cases, label) if row.count else _cites_all(text_cases)
            sentences.append(
                f"In the report-matched section, {row.count} of {text_stats.n_cases} "
                f"cases mention {label.replace('_', ' ')}; this reflects your "
                f"description, not prevalence {citations}."
            )
    elif text_cases and not label:
        text_stats = by_section["text"]
        top = [item for item in text_stats.rows if item.count][:1]
        if top:
            sentences.append(
                f"The report-matched section contains {text_stats.n_cases} cases; "
                f"the most common matching finding is "
                f"{top[0].label.replace('_', ' ')} in {top[0].count} of them "
                f"{_cites(text_cases, top[0].label)}."
            )

    if not image_cases and label:
        sentences.append(
            f"I cannot say how common {label.replace('_', ' ')} is among similar "
            "cases without an image or a study ID; the report-matched section "
            "only reflects your description."
        )

    sentences.append("These are similar past cases, not your case.")
    return " ".join(sentences).replace(" .", ".").replace(" ,", ",").strip()


def section_heading(section: str) -> str:
    return SECTION_TITLES[section]