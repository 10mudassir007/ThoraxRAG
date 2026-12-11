"""Whole-system RAGAS evaluation (retrieval + generation).

This is a standalone CLI script.  It does not use the FastAPI endpoints; it
runs ``src.rag.pipeline.ask`` directly on a sample of questions, builds a RAGAS
dataset (answer, retrieved contexts, reference), and scores both retrieval and
generation.

Metrics
-------
- retrieval (ground truth): label-based precision, hit@k, average precision and
  label coverage against the dataset labels
- generation (RAGAS): faithfulness, answer relevancy, answer correctness
  against a reference built from those dataset labels and the computed stats
  (not from another LLM summary)
- coverage: fraction of returned cases that carry an image, plus the existing
  citation/numeric verification from the pipeline

The CSV keeps the question, answer, reference and gold label so every score can
be audited.

Usage
-----
    $env:QDRANT_LOCAL_PATH = "data/qdrant_local"
    python -m src.eval.ragas_eval --n 10 --provider gemini

``--provider`` selects the RAGAS judge (``gemini`` or ``groq``).  The answers
themselves come from the pipeline's normal primary/fallback choice.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import pandas as pd

from src.eval.rag_eval import (
    DEFAULT_SEED,
    Question,
    _image_card_coverage,
    build_answerable,
    build_text_only,
)
from src.rag import config
from src.rag.confidence import case_contexts
from src.rag.corpus import get_corpus
from src.rag.generate import label_in_question, llm_available
from src.rag.pipeline import ANSWERABLE, ask
from src.rag.stats import stats_from_dicts

DEFAULT_OUTPUT = config.RESULTS_DIR / "ragas_eval.csv"


def _sections_from_result(result: dict) -> dict[str, list[dict]]:
    return {
        section["section"]: section["cases"] for section in result.get("sections", [])
    }


def _gold_label(item: Question, result: dict, corpus) -> str | None:
    if item.label:
        return item.label
    return label_in_question(item.question, corpus)


def _section_row(
    result: dict, section: str, label: str
) -> tuple[dict | None, dict | None]:
    for payload in result.get("stats", []):
        if payload["section"] != section:
            continue
        for row in payload["labels"]:
            if row["label"] == label:
                return payload, row
    return None, None


def _gold_reference(item: Question, result: dict, corpus) -> str:
    """Label-grounded reference, not an LLM-generated summary."""
    preferred = (
        "image"
        if any(section["section"] == "image" for section in result.get("sections", []))
        else "text"
    )
    scope = "visually similar" if preferred == "image" else "report-matched"
    payload = next(
        (
            item_payload
            for item_payload in result.get("stats", [])
            if item_payload["section"] == preferred
        ),
        None,
    )
    if payload is None:
        return "The retrieved cases do not provide a ground-truth label count."

    if item.question.lower().startswith("which findings"):
        top = [
            (row["label"], row["count"])
            for row in payload["labels"]
            if row["count"] > 0
        ][:3]
        listed = ", ".join(
            f"{label.replace('_', ' ')} in {count}" for label, count in top
        )
        caveat = (
            " This reflects the description, not prevalence."
            if preferred == "text"
            else ""
        )
        return (
            f"Among the {payload['n_cases']} {scope} cases the most frequent "
            f"labels are {listed}.{caveat} These are similar past cases, not "
            f"the user's case."
        )

    if preferred == "text":
        # The question is a report description, not a study ID.  There is no
        # external gold label for "what do similar reports say", so the reference
        # uses the finding the report-matched cases actually support most often
        # (still computed from dataset labels, not generated).
        named = label_in_question(item.question, corpus)
        if named:
            label = named
        else:
            label = next(
                (
                    row["label"]
                    for row in payload["labels"]
                    if row["count"] > 0
                ),
                None,
            )
    else:
        label = _gold_label(item, result, corpus)

    if not label:
        return (
            "The retrieved cases do not provide a ground-truth label count for "
            "this question."
        )
    payload, row = _section_row(result, preferred, label)
    if payload is None or row is None:
        return (
            f"The retrieved cases do not include a ground-truth count for "
            f"{label.replace('_', ' ')}."
        )
    pretty = label.replace("_", " ")
    if preferred == "image":
        return (
            f"{row['count']} of the {payload['n_cases']} visually similar cases "
            f"carry {pretty}; the corpus base rate is "
            f"{row['base_rate'] * 100:.1f}%. These are similar past cases, not "
            f"the user's case."
        )
    return (
        f"{row['count']} of the {payload['n_cases']} report-matched cases mention "
        f"{pretty}; the corpus base rate is {row['base_rate'] * 100:.1f}%. "
        f"This reflects the description, not prevalence. These are similar past "
        f"cases, not the user's case."
    )


def _retrieval_ground_truth(
    item: Question, result: dict, label: str | None
) -> dict[str, object]:
    """Label-based retrieval metrics (ground truth from dataset labels)."""
    section = "image" if item.group == "answerable" else "text"
    cases = next(
        (
            section_payload["cases"]
            for section_payload in result.get("sections", [])
            if section_payload["section"] == section
        ),
        [],
    )
    empty = {
        "retrieval_precision": None,
        "retrieval_hit": None,
        "retrieval_ap": None,
        "retrieval_label_coverage": None,
    }
    if not label or not cases:
        return empty
    relevant = [
        1 if label in (case.get("labels") or []) else 0 for case in cases
    ]
    total_relevant = sum(relevant)
    precision = total_relevant / len(relevant)
    if total_relevant:
        cumulative = 0
        ap_sum = 0.0
        for rank, rel in enumerate(relevant, start=1):
            if rel:
                cumulative += 1
                ap_sum += cumulative / rank
        average_precision = ap_sum / total_relevant
    else:
        average_precision = 0.0
    return {
        "retrieval_precision": round(precision, 6),
        "retrieval_hit": 1.0 if total_relevant else 0.0,
        "retrieval_ap": round(average_precision, 6),
        "retrieval_label_coverage": round(precision, 6),
    }


def _contexts(result: dict, max_contexts: int = 20) -> list[str]:
    stats = stats_from_dicts(result.get("stats", []))
    return case_contexts(_sections_from_result(result), stats)[:max_contexts]


def build_questions(n: int, text_fraction: float, seed: int) -> list[Question]:
    corpus = get_corpus()
    n_text = max(0, min(n, round(n * text_fraction)))
    n_study = n - n_text
    questions = []
    if n_study:
        questions.extend(build_answerable(corpus, n_study, seed))
    if n_text:
        questions.extend(build_text_only(corpus, n_text, seed))
    return questions


def run(
    *,
    n: int = 10,
    text_fraction: float = 0.4,
    seed: int = DEFAULT_SEED,
    provider: str = "gemini",
    output: Path = DEFAULT_OUTPUT,
    max_contexts: int = 20,
) -> pd.DataFrame:
    if not llm_available():
        raise SystemExit(
            "No LLM provider is configured; set GEMINI_API_KEY + GEMINI_MODEL "
            "or GROQ_API_KEY + GROQ_MODEL."
        )

    warnings.filterwarnings("ignore", category=DeprecationWarning)
    from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
    from ragas.embeddings.base import LangchainEmbeddingsWrapper
    from ragas.llms.base import LangchainLLMWrapper
    from ragas.metrics import (
        answer_correctness,
        answer_relevancy,
        faithfulness,
    )

    from src.rag.embeddings import BiomedClipEmbeddings
    from src.rag.judge import make_judge

    questions = build_questions(n, text_fraction, seed)
    corpus = get_corpus()
    samples = []
    rows = []
    for item in questions:
        result = ask(
            item.question,
            study_id=item.study_id,
            allow_template_fallback=False,
            compute_confidence=False,
        )
        contexts = _contexts(result, max_contexts)
        gold_label = _gold_label(item, result, corpus)
        reference = _gold_reference(item, result, corpus)
        ground_truth = _retrieval_ground_truth(item, result, gold_label)
        verification = result.get("verification") or {}
        rows.append(
            {
                "group": item.group,
                "study_id": item.study_id,
                "gold_label": gold_label,
                "question": item.question,
                "answer": result.get("answer"),
                "reference": reference,
                "status": result["status"],
                "generator": result.get("generator"),
                "n_contexts": len(contexts),
                "image_card_coverage": _image_card_coverage(
                    [
                        case
                        for section in result.get("sections", [])
                        for case in section["cases"]
                    ]
                ),
                "citation_validity": verification.get("citation_validity"),
                "numeric_claims": verification.get("numeric_claims"),
                "numeric_ok": verification.get("numeric_ok"),
                "dropped_sentences": len(
                    verification.get("dropped_sentences") or []
                ),
                **ground_truth,
            }
        )
        if result["status"] != ANSWERABLE or not result.get("answer"):
            continue
        samples.append(
            SingleTurnSample(
                user_input=item.question,
                response=result["answer"],
                retrieved_contexts=contexts,
                reference=reference,
            )
        )

    if not samples:
        raise SystemExit("No answered samples to score; check the pipeline output.")

    answer_relevancy.strictness = 1
    metrics = [
        faithfulness,
        answer_relevancy,
        answer_correctness,
    ]
    dataset = EvaluationDataset(samples=samples)
    workers = 2 if provider == "groq" else 8
    result = evaluate(
        dataset,
        metrics=metrics,
        llm=LangchainLLMWrapper(make_judge(provider)),
        embeddings=LangchainEmbeddingsWrapper(BiomedClipEmbeddings()),
        raise_exceptions=False,
        show_progress=False,
        run_config=RunConfig(timeout=600, max_retries=3, max_workers=workers),
    )
    frame = result.to_pandas()

    metric_columns = [
        column
        for column in (
            "faithfulness",
            "answer_relevancy",
            "answer_correctness",
        )
        if column in frame.columns
    ]
    scored_rows = [
        row for row in rows if row["status"] == ANSWERABLE
    ]
    for row, (_, scores) in zip(scored_rows, frame.iterrows(), strict=False):
        for column in metric_columns:
            row[column] = scores.get(column)

    table = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)

    print("RAGAS whole-system evaluation")
    print(f"  questions: {len(questions)} ({len(scored_rows)} answered)")
    print(f"  judge: {provider}")
    print(f"  answers: {', '.join(sorted({r.get('generator') or 'n/a' for r in rows}))}")
    print()
    print("Retrieval (ground truth, dataset labels)")
    for column in (
        "retrieval_precision",
        "retrieval_hit",
        "retrieval_ap",
        "retrieval_label_coverage",
    ):
        if column in table.columns:
            print(f"  {column:28s} {table[column].mean():.4f}")
    print()
    print("Coverage")
    if "image_card_coverage" in table.columns:
        print(f"  {'image_card_coverage':28s} {table['image_card_coverage'].mean():.4f}")
    print()
    print("Generation (RAGAS)")
    for column in ("faithfulness", "answer_relevancy", "answer_correctness"):
        if column in table.columns:
            print(f"  {column:20s} {table[column].mean():.4f}")
    print()
    print("Verification")
    for column in ("citation_validity", "numeric_ok", "numeric_claims", "dropped_sentences"):
        if column in table.columns:
            print(f"  {column:20s} {table[column].mean():.4f}")
    print()
    print(table.to_string(index=False, max_colwidth=40))
    print(f"\nWrote {output} ({len(table)} rows)")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RAGAS evaluation of retrieval and generation."
    )
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--text-fraction", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--provider",
        choices=["gemini", "groq"],
        default="gemini",
        help="RAGAS judge provider",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-contexts", type=int, default=20)
    args = parser.parse_args()
    run(
        n=args.n,
        text_fraction=args.text_fraction,
        seed=args.seed,
        provider=args.provider,
        output=args.output,
        max_contexts=args.max_contexts,
    )


if __name__ == "__main__":
    main()