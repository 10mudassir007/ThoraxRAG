"""Answer generation.

Gemini is the primary provider; Groq is the fallback.  Each model name comes
from environment variables (``GEMINI_MODEL`` / ``GROQ_MODEL``), with no
hardcoded model.  If Gemini is configured but the call fails, Groq is tried; if
neither provider is configured the pipeline returns retrieval-only evidence.
``rag_eval`` may opt into the deterministic extractive generator below so the
verifier and metrics can run offline.
"""

from __future__ import annotations

from src.rag import config
from src.rag.context import SECTION_TITLES, build_prompt
from src.rag.corpus import RagCorpus
from src.rag.stats import SectionStats


def gemini_available() -> bool:
    return bool(config.GEMINI_API_KEY and config.GEMINI_MODEL)


def groq_available() -> bool:
    return bool(config.GROQ_API_KEY and config.GROQ_MODEL)


def llm_available() -> bool:
    return gemini_available() or groq_available()


def llm_provider() -> str | None:
    """Primary provider that will be tried first, or None."""
    if gemini_available():
        return "gemini"
    if groq_available():
        return "groq"
    return None


def llm_status() -> dict[str, object]:
    """Provider configuration for the health endpoint."""
    return {
        "configured": llm_available(),
        "primary": llm_provider(),
        "gemini": gemini_available(),
        "groq": groq_available(),
        "gemini_model": config.GEMINI_MODEL or None,
        "groq_model": config.GROQ_MODEL or None,
    }


def missing_llm_reason() -> str:
    missing = []
    if not config.GEMINI_API_KEY:
        missing.append("GEMINI_API_KEY")
    if not config.GEMINI_MODEL:
        missing.append("GEMINI_MODEL")
    if not config.GROQ_API_KEY:
        missing.append("GROQ_API_KEY")
    if not config.GROQ_MODEL:
        missing.append("GROQ_MODEL")
    return (
        "Generation is disabled because no LLM provider is configured (missing "
        + ", ".join(missing)
        + "). Set GEMINI_API_KEY + GEMINI_MODEL, or GROQ_API_KEY + GROQ_MODEL. "
        "Retrieved evidence and computed stats are shown below."
    )


def generate_gemini(question: str, context_text: str) -> str:
    """Call Gemini with the grounded prompt.  Model name comes from env."""
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=config.GEMINI_API_KEY,
        http_options=types.HttpOptions(
            timeout=config.LLM_REQUEST_TIMEOUT_SECONDS * 1000
        ),
    )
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


def generate_groq(question: str, context_text: str) -> str:
    """Call Groq with the grounded prompt.  Model name comes from env.

    Groq's reasoning models can burn the whole completion budget on reasoning
    and return no answer text.  The call caps total completion tokens, asks for
    low reasoning effort, and hides reasoning; if reasoning still exhausts the
    budget, it retries once with reasoning disabled.
    """
    from groq import Groq

    client = Groq(
        api_key=config.GROQ_API_KEY,
        timeout=config.LLM_REQUEST_TIMEOUT_SECONDS,
        max_retries=1,
    )
    prompt = build_prompt(question, context_text)

    def complete(effort: str):
        return client.chat.completions.create(
            model=config.GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_completion_tokens=config.GROQ_MAX_COMPLETION_TOKENS,
            reasoning_effort=effort,
            reasoning_format=config.GROQ_REASONING_FORMAT,
        )

    response = complete(config.GROQ_REASONING_EFFORT)
    text = (response.choices[0].message.content or "").strip()
    if not text:
        # Reasoning used the whole budget; ask again without reasoning.
        response = complete("none")
        text = (response.choices[0].message.content or "").strip()
    if not text:
        raise RuntimeError("Groq returned an empty response after disabling reasoning")
    return text


def generate_llm(question: str, context_text: str) -> tuple[str, str, str | None]:
    """Generate with Gemini, falling back to Groq.

    Returns ``(text, provider, fallback_from)``.  ``fallback_from`` is
    ``"gemini"`` when Gemini was configured but failed and Groq answered.
    """
    errors: list[str] = []
    fallback_from: str | None = None

    if gemini_available():
        try:
            return generate_gemini(question, context_text), "gemini", None
        except Exception as exc:  # noqa: BLE001 - fall back on any provider error
            errors.append(f"gemini: {exc}")
            fallback_from = "gemini"

    if groq_available():
        try:
            return generate_groq(question, context_text), "groq", fallback_from
        except Exception as exc:  # noqa: BLE001 - report the combined failure
            errors.append(f"groq: {exc}")

    if not errors:
        raise RuntimeError("no LLM provider is configured")
    raise RuntimeError("all configured LLM providers failed: " + "; ".join(errors))


def generate_gemini_stream(question: str, context_text: str):
    """Yield Gemini answer text chunk by chunk."""
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=config.GEMINI_API_KEY,
        http_options=types.HttpOptions(
            timeout=config.LLM_REQUEST_TIMEOUT_SECONDS * 1000
        ),
    )
    stream = client.models.generate_content_stream(
        model=config.GEMINI_MODEL,
        contents=build_prompt(question, context_text),
        config=types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=700,
        ),
    )
    for chunk in stream:
        text = getattr(chunk, "text", None) or ""
        if text:
            yield text


def generate_groq_stream(question: str, context_text: str, effort: str | None = None):
    """Yield Groq answer text chunk by chunk (reasoning hidden)."""
    from groq import Groq

    client = Groq(
        api_key=config.GROQ_API_KEY,
        timeout=config.LLM_REQUEST_TIMEOUT_SECONDS,
        max_retries=1,
    )
    stream = client.chat.completions.create(
        model=config.GROQ_MODEL,
        messages=[{"role": "user", "content": build_prompt(question, context_text)}],
        temperature=0.2,
        max_completion_tokens=config.GROQ_MAX_COMPLETION_TOKENS,
        reasoning_effort=effort or config.GROQ_REASONING_EFFORT,
        reasoning_format=config.GROQ_REASONING_FORMAT,
        stream=True,
    )
    for chunk in stream:
        choices = getattr(chunk, "choices", None) or []
        if not choices:
            continue
        delta = getattr(choices[0], "delta", None)
        text = getattr(delta, "content", None) or ""
        if text:
            yield text


def _chained(first: str, rest):
    yield first
    yield from rest


def start_llm_stream(
    question: str, context_text: str
) -> tuple[str, str | None, object]:
    """Start a streaming completion, prefetching the first chunk.

    Returns ``(provider, fallback_from, chunks)``.  Errors before the first
    chunk fall back to the next provider; a provider that yields nothing is
    treated as a failure so the answer never hangs on an empty stream.
    """
    errors: list[str] = []
    fallback_from: str | None = None

    if gemini_available():
        try:
            iterator = generate_gemini_stream(question, context_text)
            first = next(iterator)
            return "gemini", None, _chained(first, iterator)
        except Exception as exc:  # noqa: BLE001 - fall back before any output
            errors.append(f"gemini: {exc}")
            fallback_from = "gemini"

    if groq_available():
        for effort in (config.GROQ_REASONING_EFFORT, "none"):
            try:
                iterator = generate_groq_stream(
                    question, context_text, effort=effort
                )
                first = next(iterator)
                return "groq", fallback_from, _chained(first, iterator)
            except StopIteration:
                errors.append("groq: empty response")
                continue
            except Exception as exc:  # noqa: BLE001 - report the provider error
                errors.append(f"groq: {exc}")
                break

    if not errors:
        raise RuntimeError("no LLM provider is configured")
    raise RuntimeError("all configured LLM providers failed: " + "; ".join(errors))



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
    verifier / grounding logic when no LLM key is configured.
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