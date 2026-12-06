# ThoraxRAG

ThoraxRAG is a chest X-ray similar-case retrieval project over the IU X-Ray (Open-i / Indiana University Chest X-ray Collection) dataset. Given a query chest X-ray (and optionally text), the goal is to retrieve similar prior cases with their radiology reports and finding labels.

> **Disclaimer:** This project is for research and education only. It is **not** a medical device and must not be used for diagnosis or treatment decisions.

## What’s in this repo (current)

- **Report parsing** (`src/data/parse_reports.py`): parses IU X-Ray XML reports into study/image Parquet tables with basic sanity counts.
- **Finding labeler** (`src/data/labeler.py`): negation-aware MeSH + text rule labeler for tracked chest X-ray findings (with `normal` / `other_abnormal` fallbacks).
- **Project config** (`configs/default.yaml`): canonical paths and tracked finding taxonomy.
- **Tests** (`tests/`): unit tests for parsing and labeling.
- **Project plan** (`xray_similar_case_retrieval_plan.md`): evaluation protocol, baselines, and roadmap.

## Dataset

See [`DATA.md`](DATA.md) for dataset details and local data layout. Raw/derived data is stored under `data/` (gitignored) and is not committed.

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --dev
```

## Run tests

```bash
# PowerShell
$env:PYTHONPATH='.'; uv run pytest -q
```

## Parse IU X-Ray reports

```bash
uv run python -m src.data.parse_reports --reports-dir data/NLMCXR_reports/ecgen-radiology --images-dir data/NLMCXR_png --out-dir data/processed
```

## Planned next steps

- Study-level stratified splits and frozen evaluation protocol
- BiomedCLIP image/text embeddings (CPU)
- Qdrant indexing + retrieval modes (image-image, image-text, text, fusion)
- Per-finding evaluation (Recall@k, Precision@k, nDCG@k, mAP)
- Grounded report-summary layer (retrieval-cited only) and demo UI
