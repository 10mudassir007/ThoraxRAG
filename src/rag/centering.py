"""The saved report-v1 centering mean.

The report-v1 text arm centers both the query and the report vectors with the
mean of the report embeddings before computing cosine similarity.  That mean is
computed once, saved to ``models/report_v1_centering.npz``, and loaded here; it
is never recomputed at query time.

Build it once with::

    python -m src.rag.centering
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.rag import config


def build_report_centering(
    embeddings_path: Path = config.REPORT_EMBEDDINGS,
    out_path: Path = config.REPORT_CENTERING_PATH,
) -> dict[str, object]:
    """Compute and save the report-v1 centering mean from the report artifact."""
    vectors = np.load(embeddings_path)
    if vectors.ndim != 2 or vectors.shape[1] != 512:
        raise ValueError(f"report embeddings shape {vectors.shape}; expected (n, 512)")
    mean = vectors.astype(np.float64).mean(axis=0)
    if mean.shape != (512,) or not np.all(np.isfinite(mean)):
        raise ValueError(f"invalid report centering mean shape {mean.shape}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        mean=mean.astype(np.float64),
        n_rows=np.int64(vectors.shape[0]),
        dim=np.int64(vectors.shape[1]),
        index_version=np.array("report-v1"),
        source=np.array(str(embeddings_path)),
        created_at=np.array(datetime.now(timezone.utc).isoformat()),
    )
    return {
        "path": str(out_path),
        "n_rows": int(vectors.shape[0]),
        "dim": int(vectors.shape[1]),
        "norm": float(np.linalg.norm(mean)),
    }


def load_report_centering(
    path: Path = config.REPORT_CENTERING_PATH,
) -> np.ndarray:
    """Load the saved report-v1 centering mean."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"report-v1 centering mean not found: {path}; "
            "run `python -m src.rag.centering` once to save it"
        )
    with np.load(path) as data:
        mean = np.asarray(data["mean"], dtype=np.float64)
        index_version = str(data["index_version"]) if "index_version" in data else ""
    if mean.shape != (512,) or not np.all(np.isfinite(mean)):
        raise RuntimeError(f"{path}: invalid centering mean shape {mean.shape}")
    if index_version != "report-v1":
        raise RuntimeError(
            f"{path}: index_version={index_version!r}, expected 'report-v1'"
        )
    return mean


def main() -> None:
    summary = build_report_centering()
    print(
        f"Saved report-v1 centering mean: {summary['path']} "
        f"({summary['n_rows']} rows, dim={summary['dim']}, "
        f"norm={summary['norm']:.6f})"
    )


if __name__ == "__main__":
    main()