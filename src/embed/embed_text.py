"""Embed IU X-Ray indication and report text with BiomedCLIP on CPU.

Two text artifacts are written separately and never combined:

- indication: one row per study whose indication has at least 3 content words
  after stripping age/gender boilerplate, digits and punctuation.
- report: one row per study, from findings + impression.

Each artifact is a float32 .npy of L2-normalized vectors, a parquet row->study_id
index, and a metadata JSON. The indication directory also stores has_indication
for every study in studies.parquet.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.embed.embed_images import MODEL_NAME

DEFAULT_STUDIES_PARQUET = Path("data/processed/studies.parquet")
DEFAULT_OUT_DIR = Path("data/embeddings/text")
DEFAULT_BATCH_SIZE = 64
CONTEXT_LENGTH = 256
EXPECTED_DIM = 512
MIN_INDICATION_WORDS = 3
INDICATION_INDEX_VERSION = "indication-v1"
REPORT_INDEX_VERSION = "report-v1"

_DIGITS_RE = re.compile(r"\d+")
_BOILERPLATE_RE = re.compile(r"\b(?:year|years|yr|yrs|old|male|female|woman|man)\b", re.IGNORECASE)
_DASH_RE = re.compile(r"[-–—]")
_PUNCT_RE = re.compile(r"[^\w\s]")


@dataclass(frozen=True)
class ArtifactSummary:
    """Basic integrity checks for one saved embedding artifact."""

    name: str
    rows: int
    dim: int
    norm_min: float
    norm_max: float
    nan_count: int
    truncated: int
    path: Path


def indication_content_words(text: str) -> list[str]:
    """Strip age/gender boilerplate, digits and punctuation, then return remaining words."""
    cleaned = text.lower()
    cleaned = _DIGITS_RE.sub(" ", cleaned)
    cleaned = _DASH_RE.sub(" ", cleaned)
    cleaned = _PUNCT_RE.sub(" ", cleaned)
    cleaned = _BOILERPLATE_RE.sub(" ", cleaned)
    return cleaned.split()


def has_usable_indication(text: str, min_words: int = MIN_INDICATION_WORDS) -> bool:
    """True when the indication has enough content words to embed on its own."""
    return len(indication_content_words(text)) >= min_words


def report_text(findings: str, impression: str) -> str:
    """Join findings and impression with a single space."""
    return " ".join(part.strip() for part in (findings, impression) if part.strip())


def token_counts(tokenizer: object, texts: Sequence[str]) -> np.ndarray:
    """Number of tokenizer ids per text, including special tokens."""
    return np.array(
        [len(tokenizer.encode(text, add_special_tokens=True)) for text in texts],
        dtype=np.int32,
    )


def load_biomedclip_text_encoder(
    model_name: str = MODEL_NAME,
    device: str = "cpu",
) -> tuple[object, object]:
    """Return (normalized batch encoder, tokenizer) for the BiomedCLIP text tower."""
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(model_name, device=device)
    model.eval()
    tokenizer = open_clip.get_tokenizer(model_name)

    @torch.no_grad()
    def encode_batch(texts: Sequence[str]) -> np.ndarray:
        tokens = tokenizer(list(texts), context_length=CONTEXT_LENGTH).to(device)
        feats = model.encode_text(tokens)
        feats = torch.nn.functional.normalize(feats, p=2, dim=-1)
        return feats.cpu().numpy().astype(np.float32)

    return encode_batch, tokenizer


def embed_texts(
    texts: Sequence[str],
    encode_batch: object,
    batch_size: int = DEFAULT_BATCH_SIZE,
    desc: str = "embedding",
) -> np.ndarray:
    """Embed texts in batches with a progress bar; returns float32 (n, dim)."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    batches: list[np.ndarray] = []
    starts = range(0, len(texts), batch_size)
    for start in tqdm(starts, desc=desc, unit="batch"):
        batches.append(encode_batch(list(texts[start : start + batch_size])))

    if not batches:
        return np.zeros((0, EXPECTED_DIM), dtype=np.float32)
    vectors = np.concatenate(batches, axis=0).astype(np.float32)
    if vectors.shape[1] != EXPECTED_DIM:
        raise ValueError(f"expected dim {EXPECTED_DIM}, got {vectors.shape[1]}")
    return vectors


def save_artifact(
    name: str,
    vectors: np.ndarray,
    study_ids: Sequence[str],
    fields_used: Sequence[str],
    index_version: str,
    out_dir: Path,
    model_name: str,
    truncated: int,
) -> ArtifactSummary:
    """Save vectors, row->study index, and metadata JSON for one artifact."""
    if vectors.shape[0] != len(study_ids):
        raise ValueError("vector rows and study ids must have identical lengths")

    norms = np.linalg.norm(vectors, axis=1)
    summary = ArtifactSummary(
        name=name,
        rows=int(vectors.shape[0]),
        dim=int(vectors.shape[1]),
        norm_min=float(norms.min()) if len(norms) else float("nan"),
        norm_max=float(norms.max()) if len(norms) else float("nan"),
        nan_count=int(np.isnan(vectors).sum()),
        truncated=int(truncated),
        path=out_dir,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "embeddings.npy", vectors)

    index = pd.DataFrame({"row": np.arange(len(study_ids), dtype=np.int64), "study_id": study_ids})
    index.to_parquet(out_dir / "index.parquet", index=False)

    meta = {
        "artifact": name,
        "index_version": index_version,
        "model_id": model_name,
        "dim": summary.dim,
        "context_length": CONTEXT_LENGTH,
        "fields_used": list(fields_used),
        "normalization": "l2",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "open_clip_version": metadata.version("open-clip-torch"),
        "torch_version": torch.__version__,
        "n_rows": summary.rows,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return summary


def nearest_indications(
    queries: Sequence[str],
    encode_batch: object,
    vectors: np.ndarray,
    study_ids: Sequence[str],
    texts: Sequence[str],
    top_k: int = 5,
) -> dict[str, list[tuple[str, float, str]]]:
    """Return top-k nearest indication rows for each query string."""
    query_vectors = encode_batch(list(queries))
    similarities = vectors @ query_vectors.T

    results: dict[str, list[tuple[str, float, str]]] = {}
    for col, query in enumerate(queries):
        order = np.argsort(-similarities[:, col])[:top_k]
        results[query] = [
            (study_ids[idx], float(similarities[idx, col]), texts[idx]) for idx in order
        ]
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Embed indication and report text with BiomedCLIP on CPU."
    )
    parser.add_argument("--studies-parquet", type=Path, default=DEFAULT_STUDIES_PARQUET)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--model", type=str, default=MODEL_NAME)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    studies = pd.read_parquet(args.studies_parquet)
    study_ids = studies["study_id"].astype(str).tolist()

    indications = studies["indication"].fillna("").astype(str).str.strip()
    usable = indications.map(has_usable_indication)
    indication_flags = pd.DataFrame(
        {"study_id": study_ids, "has_indication": usable.to_numpy(dtype=bool)}
    )

    report_texts = [
        report_text(findings, impression)
        for findings, impression in zip(studies["findings"], studies["impression"], strict=False)
    ]
    empty_reports = sum(1 for text in report_texts if text == "")

    passing_mask = usable.to_numpy()
    indication_texts = indications[passing_mask].tolist()
    indication_ids = [study_id for study_id, keep in zip(study_ids, passing_mask, strict=False) if keep]

    encode_batch, tokenizer = load_biomedclip_text_encoder(
        model_name=args.model, device=args.device
    )

    indication_counts = token_counts(tokenizer, indication_texts)
    indication_vectors = embed_texts(
        indication_texts, encode_batch, batch_size=args.batch_size, desc="indication"
    )
    indication_truncated = int((indication_counts > CONTEXT_LENGTH).sum())
    indication_summary = save_artifact(
        "indication",
        indication_vectors,
        indication_ids,
        fields_used=["indication"],
        index_version=INDICATION_INDEX_VERSION,
        out_dir=args.out_dir / "indication",
        model_name=args.model,
        truncated=indication_truncated,
    )
    indication_flags.to_parquet(args.out_dir / "indication" / "has_indication.parquet", index=False)

    report_counts = token_counts(tokenizer, report_texts)
    report_vectors = embed_texts(
        report_texts, encode_batch, batch_size=args.batch_size, desc="report"
    )
    report_truncated = int((report_counts > CONTEXT_LENGTH).sum())
    report_summary = save_artifact(
        "report",
        report_vectors,
        study_ids,
        fields_used=["findings", "impression"],
        index_version=REPORT_INDEX_VERSION,
        out_dir=args.out_dir / "report",
        model_name=args.model,
        truncated=report_truncated,
    )

    print(f"Model: {args.model}")
    print(f"Dim: {indication_summary.dim} (context_length={CONTEXT_LENGTH})")
    print(f"Indications passing 3+ content words: {int(passing_mask.sum())}/{len(studies)}")
    print(f"Empty report texts: {empty_reports}/{len(studies)}")
    for summary in (indication_summary, report_summary):
        print(
            f"{summary.name}: rows={summary.rows}, "
            f"norms={summary.norm_min:.6f}..{summary.norm_max:.6f}, "
            f"nans={summary.nan_count}, truncated_at_256={summary.truncated}, "
            f"path={summary.path}"
        )

    print()
    queries = ["chest pain", "dyspnea", "preop"]
    neighbors = nearest_indications(
        queries, encode_batch, indication_vectors, indication_ids, indication_texts
    )
    for query in queries:
        print(f"Nearest indications for {query!r}:")
        for study_id, similarity, text in neighbors[query]:
            print(f"  {similarity:.4f}  {study_id}  {text}")


if __name__ == "__main__":
    main()
