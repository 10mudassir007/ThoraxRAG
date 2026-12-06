# Data

This project uses chest X-ray images paired with radiology reports for a similar-case retrieval system.

## Primary dataset: IU X-Ray (Open-i, Indiana University Chest X-ray Collection)

- **Source:** U.S. National Library of Medicine (NLM) Open-i collection (also mirrored on Kaggle).
- **Contents:** ~3,955 radiology reports and ~7,470 chest X-ray images (frontal and lateral views per study).
- **Report fields (XML):** comparison, indication, findings, impression, and MeSH-style tags; each report is linked to its associated image file names and view type.
- **Download artifacts:** `NLMCXR_png.tgz` (images) and `NLMCXR_reports.tgz` (reports).
- **Why this dataset:** open access (no credentialing wait), small enough for CPU-only experimentation, and reports are paired with images.

> Before downloading, verify the current Open-i/Kaggle links and the dataset terms of use.

## Optional extension: ROCOv2 (chest subsample)

- **Contents:** radiology images with captions and concept labels across modalities.
- **Planned use:** only a chest-related subsample, kept as a separate experiment (captions differ in distribution from full IU X-Ray reports, so it is not mixed into the main index).

## Not used

- **MIMIC-CXR** and **CheXpert**: larger/better-known alternatives, but require credentialing or access approval. Considered future work.

## Local data layout

Downloaded and derived data are stored under `data/` (gitignored):

- `data/raw/` — downloaded archives (`NLMCXR_png.tgz`, `NLMCXR_reports.tgz`).
- `data/processed/` — parsed/derived artifacts (e.g., `parsed.parquet`, `labels.parquet`, `splits.json`).

No raw data or derived datasets are committed to the repository.
