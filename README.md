# ThoraxRAG

Similar-case retrieval over the IU X-Ray chest radiograph collection. Given one or two chest X-rays (or an existing study), ThoraxRAG retrieves the most similar past studies and shows their original labels and reports. It is a research prototype, not a diagnostic system.

> **Not for clinical use.** This is a research and education project. It is not a medical device, it has not been clinically validated, and it must not be used for diagnosis, triage, or treatment decisions.

## What it is

ThoraxRAG is a CPU-only retrieval pipeline over **IU X-Ray** (Open-i / Indiana University Chest X-ray Collection):

- **Images** are embedded with **BiomedCLIP** (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`) on CPU.
- A study is represented by the normalized mean of its frontal/lateral image embeddings.
- A **17-dimensional supervised projection** turns that image vector into a predicted label profile: one logistic-regression logit per tracked finding, trained on frozen image features.
- The projected vectors are indexed in **Qdrant** and searched by cosine similarity to return similar studies, with each result's dataset labels, findings, and impression.
- The shipped index is `proj-v1`: 3,851 studies, 17 dimensions, cosine distance, cross-fit over the five study folds.

The demo never predicts labels or probabilities for the query image. Labels shown on result cards belong to the retrieved studies. When the query is an existing dataset study, its own IU X-Ray labels are shown for comparison and labels shared with the query are highlighted.

## Question and answer

**Does image + text retrieval beat image-only retrieval, especially on rare findings?**

**No, not in any practical sense.** The text arm is an indication-text embedding, not the full report. It is available for 2,112 of 3,955 studies (those with at least three content words in the indication). Fusing it with centered image retrieval changed macro MAP by **+0.00056** (95% CI **+0.00012 to +0.00098**) over all 3,851 image-backed queries. That is a 0.06 percentage-point change: statistically detectable on a query set this large, but not useful.

The rare-finding result is the important one. Rarest-8 P@10 changed by **-0.00076** (95% CI **-0.00401 to +0.00242**): no improvement. On the 2,046 queries that have an indication, fusion gave **+0.00095** macro MAP (95% CI **+0.00024 to +0.00169**) and **-0.00145** rarest-8 P@10 (95% CI **-0.00728 to +0.00441**). Indication-only fusion gave no practical gain.

Text-only indication retrieval was also weaker than the image arm: **12.20%** macro P@10 (95% CI **11.48 to 12.92**) on 2,112 indication queries, compared with **18.92%** for centered image retrieval on the 2,046-query indication subset. The useful gains came from **image centering** and the **supervised projection**, both image-only. The oracle below is leaky by construction (report text vs report-derived labels), so it is a ceiling, not a target; the indication field itself carries little finding information.

## Results

All values are **macro P@10** and **rarest-8 P@10** with 95% bootstrap CIs (1,000 resamples over query studies, seed 42). Higher is better. Every measured row comes from `results/baselines.csv`, `results/diagnostics.csv`, `results/fusion.csv`, or `results/projection.csv`.

| System | Macro P@10 | Rarest-8 P@10 |
|---|---:|---:|
| Chance (label prevalence) | 9.52% | 4.93% |
| Raw BiomedCLIP embeddings | 12.29% [11.90, 12.70] | 5.75% [5.23, 6.28] |
| Mean-centered embeddings | 18.49% [17.98, 19.00] | 11.23% [10.53, 11.97] |
| **Centered + supervised projection (`proj-v1`)** | **21.60% [20.97, 22.23]** | **14.30% [13.36, 15.32]** |
| Centered image + indication fusion | 18.55% [18.01, 19.12] | 11.15% [10.41, 11.97] |
| **ORACLE — leaky, not an achievable bound** | **25.99% [25.37, 26.62]** | **16.80% [15.83, 17.76]** |

**How to read this.** P@10 is the fraction of the top-10 retrieved studies that carry the query study's label, averaged only over queries that are positive for that label and have at least one positive candidate. Macro P@10 is the unweighted mean over the 17 tracked labels. Rarest-8 is the unweighted mean over the eight least prevalent labels: `edema_congestion`, `interstitial_opacity`, `nodule_mass`, `other_abnormal`, `pleural_effusion_or_blunting`, `vascular_calcification`, `scarring_fibrosis`, and `tortuous_aorta`. The chance row uses no sampling CI. For each label it is approximately `(n_queries - 1) / (N - 1)`, where `n_queries` is that label's query count in `results/projection.csv` and `N = 3,851` is the number of image-backed studies (the query itself is not a candidate); the macro value is the unweighted mean over all 17 labels (**9.52%**) and the rarest-8 value is the unweighted mean over those eight labels (**4.93%**).

The **ORACLE** row is leaky by construction: the query uses the study's own report embedding and the relevance labels are derived from that same report, so it is partly retrieving on its own answer key. It is a ceiling on what this text channel could do, not a target to close and not an achievable query-time result. The indication field available at query time carries little finding information.

The supervised projection also improved macro MAP over mean-centered image retrieval by **+0.03052** (95% CI **+0.02839 to +0.03248**) and rarest-8 P@10 by **+0.03071** (95% CI **+0.02215 to +0.03890**). The gain is in precision, not recall: from mean-centered to supervised, hit@10 (at least one relevant result in the top 10; the `recall@10` column in the CSVs) moved from **70.00%** to **70.38%**, while macro P@10 moved from **18.49%** to **21.60%**.

## Robustness checks

`results/failure_analysis.csv` reruns both image systems under two changes that are **not directly comparable** to the main table, because each changes the candidate set or the definition of relevance.

| Check | System | Macro P@10 | Rarest-8 P@10 |
|---|---|---:|---:|
| Remove `normal`-labeled studies from the candidate pool | Mean-centered | 21.75% [21.15, 22.28] | 14.28% [13.53, 14.97] |
| Remove `normal`-labeled studies from the candidate pool | Supervised projection | **24.18% [23.48, 24.87]** | **16.75% [15.72, 17.75]** |
| MeSH-derived positives only | Mean-centered | 16.58% [16.00, 17.18] | 11.37% [10.53, 12.17] |
| MeSH-derived positives only | Supervised projection | **19.23% [18.53, 19.90]** | **14.39% [13.44, 15.47]** |

Removing `normal` candidates raises P@10 for both systems because it removes a large, easy-to-retrieve distractor class; the ordering between systems is unchanged, and the supervised projection still leads. Restricting both query positivity and relevance to MeSH-derived positives, so text-rule-only positives no longer count, also preserves the ordering. That macro is over the **15** labels with MeSH positives: `normal` and `other_abnormal` are fallback/text labels with no MeSH mapping, so their MeSH-only rows are empty.

## What worked and why

**Mean centering fixes embedding anisotropy.** Raw BiomedCLIP image vectors appear to share a common direction, so raw cosine ranking is consistent with a ranking of "how typical" a study is rather than how similar it is to the query. Subtracting the corpus mean and renormalizing lifted macro P@10 from **12.29% to 18.49%** and rarest-8 P@10 from **5.75% to 11.23%**. PCA whitening (top 3 components removed) was not the answer: it reached only **15.83%** macro P@10, below mean centering, so the gain from centering is not just decorrelation.

**The supervised projection retrieves by predicted label profile.** The 17-d vector is the concatenation of per-label logistic-regression logits computed from frozen image features. Two studies are close when their predicted label profiles are close, not when their raw pixels are close. This raised macro P@10 from **18.49% to 21.60%** and rarest-8 P@10 from **11.23% to 14.30%**. The labels are linearly decodable from the image features (macro ROC-AUC **0.768**), which is why a simple per-label head is enough to make the projection useful. The cost is that the representation is deliberately narrow: it keeps what the labeler tracks and discards visual similarity outside those 17 labels.

## Limitations

- **Label precision is not measured.** The labels are a proxy built from MeSH terms plus negation-aware text rules, and `normal` / `other_abnormal` are fallback buckets with no MeSH mapping. `src/data/build_hand_check.py` and `score_hand_check.py` can generate and score a human sample, but no filled sample is committed, so this repository makes no measured precision claim.
- **The supervised projection optimizes agreement with the labeler.** It may discard visual similarity that matters clinically but is outside the 17 tracked labels. A 17-d bottleneck cannot represent everything in a chest radiograph.
- **Hit@10 barely improved from centering to the projection.** Mean-centered hit@10 was **70.00%** and supervised was **70.38%**; the projection's gain is precision within the top 10, not finding a relevant case at all. If a use case needs recall, this system is not enough.
- **`nodule_mass` and `other_abnormal` remain near chance.** Supervised P@10 is **5.87%** for `nodule_mass` (95% CI **4.73 to 7.12**) against a **4.75%** prevalence chance, and **5.71%** for `other_abnormal` (95% CI **4.66 to 6.65**) against **4.94%**. The rarest and least specific labels are still weak.
- **The text channel covers only 2,112 studies.** It uses indications with at least three content words after stripping age/gender boilerplate, digits, and punctuation; 1,843 studies have no usable indication. The text result is therefore not evaluated on the full corpus, and the fusion arm is restricted to the 2,046 queries with both an indication and a relevant candidate.
- **Folds are study-grouped, not patient-grouped.** Studies are split into five folds with greedy multilabel stratification. This is the closest available proxy to patient grouping, but if one patient contributes multiple studies, those studies can land in different folds and leak patient-level appearance across train and test.
- **104 of 3,955 studies have no image on disk.** They cannot enter an image → logits system and are excluded from the index and demo dropdown, leaving **3,851** indexed studies. The exclusion is printed loudly by the index builder.
- **The view classifier has no independent accuracy number.** Frontal/lateral labels come from zero-shot BiomedCLIP agreement with the filename suffix convention, then a logistic head trained on the agreeing images, with a one-frontal/one-lateral constraint for two-image studies. No held-out human-labeled view accuracy is reported.
- **The Qdrant Cloud path is not validated against a real cloud cluster.** Evaluation and the demo were exercised against the embedded local store (`data/qdrant_local`). The cloud-first target order and fallback to the embedded store were tested with an intentionally unreachable cloud URL, but no reachable `QDRANT_CLOUD_URL` / `QDRANT_CLOUD_API_KEY` was configured, so loading and retrieval against actual Qdrant Cloud storage remain untested.
- **Single-institution dataset, no clinical validation.** IU X-Ray is one institution and one acquisition era. There is no external validation, no reader study, and no regulatory review. This is not a medical device.
- **Dataset-study queries are projected in-sample in the demo.** The saved query models are trained on all 3,851 indexed studies, so when an existing dataset study is used as the query its 17-d projection is in-sample; the neighbors' indexed vectors are cross-fit, but the query vector is not. Uploaded images are out-of-sample. Dataset-study scores are therefore optimistic relative to the frozen evaluation, which uses per-fold models, and the demo does not yet read the stored cross-fit vector for dataset studies.
- **The demo is test-only.** Every route lives under `/test/`; there is no auth, rate limiting, upload hardening beyond size/type checks, or production deployment. Demo packages are behind the optional `demo` dependency group and are installed with `uv sync --extra demo`; a plain `uv sync` removes them.

## Reproduce

The raw IU X-Ray files are not committed. Place the reports under `data/NLMCXR_reports/ecgen-radiology` and the PNGs under `data/NLMCXR_png` (see [`DATA.md`](DATA.md)), then run from the repository root.

```bash
# 1. Environment
uv sync --dev

# 2. Full pipeline (parse -> folds -> embeddings -> views -> Qdrant -> index -> evaluation)
uv run python run_all.py

# 3. Tests
uv run pytest -q
```

`run_all.py` runs these steps in order:

`parse_reports`, `make_folds`, `embed_images`, `embed_text`, `classify_views`, `load_qdrant`, `build_final_index`, `run_baselines`, `diagnostics`, `run_fusion`, `run_projection`, `failure_analysis`, `indication_check`.

It skips a step when its expected output files (or Qdrant collections) already exist, prints per-step elapsed time, and stops at the first failure. Use the options to resume or rerun:

```bash
# Start at a step and continue to the end
uv run python run_all.py --from run_fusion

# Run exactly one step
uv run python run_all.py --only run_projection

# Ignore existing outputs and rerun every selected step
uv run python run_all.py --force
```

The runner inherits `QDRANT_*` from the environment and resolves targets with the same `src.index.load_qdrant.resolve_targets()` logic as the loader, including `QDRANT_LOCAL_PATH`, `QDRANT_URL` / `QDRANT_API_KEY`, and `QDRANT_CLOUD_URL` / `QDRANT_CLOUD_API_KEY` with `QDRANT_PRIORITY`. For the embedded store used by default in this project:

```powershell
$env:QDRANT_LOCAL_PATH = "data/qdrant_local"
uv run python run_all.py
```

Optional hand-check tooling is not part of the main pipeline:

```bash
uv run python -m src.data.build_hand_check
uv run python -m src.data.score_hand_check data/processed/hand_check.csv

# Create a 50/50 predicted-frontal/predicted-lateral view checklist, then score it
uv run python -m src.eval.score_view_classifier
uv run python -m src.eval.score_view_classifier --score data/processed/view_check.csv
```

The index builder writes `models/studies_proj.joblib`, `models/studies_proj.json`, and the `studies_proj` Qdrant collection. It does not modify the source artifacts in `data/processed/`, the existing embeddings, or the earlier Qdrant collections.

### Search from Python or the command line

```bash
uv run python -m src.search --image data/NLMCXR_png/CXR1_1_IM-0001-3001.png --k 10
```

```python
from src.search import search

results = search(
    ["data/NLMCXR_png/CXR1_1_IM-0001-3001.png"],
    k=10,
    exclude_study_id=None,  # set to the query's study ID for dataset studies
)
```

Each result has `study_id`, `score`, `labels`, `fold`, `findings`, `impression`, and `report`.

### Run the test demo

The demo is a throwaway FastAPI harness around `src/search.py`. Every route is under `/test/`; it has no auth, rate limiting, or production hardening. It is not part of the library and can be deleted together with `app/static/index.html` when testing is finished.

Install the optional demo group (`fastapi`, `uvicorn`, `python-multipart`, `google-genai`, `python-dotenv`):

```bash
uv sync --extra demo
```

These packages are demo-only, so a plain `uv sync` (or `uv run`) removes them; rerun `uv sync --extra demo` before using the demo again.

Point the loader at the embedded Qdrant store written by the index builder, then start the server:

```powershell
# from the repository root
$env:QDRANT_LOCAL_PATH = "data/qdrant_local"
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 7860
```

Open <http://127.0.0.1:7860/test/>. Interactive docs are at <http://127.0.0.1:7860/docs> and are marked test-only.

The page has three modes:

- **Dataset study** — pick a study ID. The study is excluded from its own results, its dataset labels and report are shown, and each result card highlights the labels it shares with the query study.
- **Upload images** — upload one or two chest X-rays. The upload is embedded and searched only; no labels or probabilities are predicted for it.
- **Ask a question** — ask about similar cases, optionally with a dataset study ID or one or two images. The answer cites retrieved cases as links to their cards, and each retrieved section shows its own label counts next to the corpus base rate.

Rank is shown prominently on every card. Scores are labeled **similarity in model space, not a probability**. The fixed banner reads: *"Research prototype. Retrieves similar past cases from IU X-Ray. It does not diagnose. Labels shown belong to the retrieved cases, not to your image."* The footer shows the active Qdrant target, `index_version`, and the held-out top-10 label-sharing statistic: *"For a query showing finding L, on average 21.6% of the top 10 results also carry L (chance: 9.5%)."* Both percentages are read live from `results/projection.csv`. The dataset-study mode re-projects the query with the all-data model, so its query vector is in-sample; see the limitation above.

For Qdrant Cloud instead of the embedded store:

```powershell
Remove-Item Env:QDRANT_LOCAL_PATH -ErrorAction SilentlyContinue
$env:QDRANT_CLOUD_URL = "https://<your-cluster>.<region>.cloud.qdrant.io:6333"
$env:QDRANT_CLOUD_API_KEY = "<api-key>"
$env:QDRANT_PRIORITY = "cloud"
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 7860
```

The cloud path is supported by the loader, but as noted in the limitations it has not been validated against a real Qdrant Cloud cluster.

## Grounded question answering (RAG)

`src/rag/` adds a question-answering layer on top of the retrieval system. It answers only from retrieved IU X-Ray cases and code-computed label counts; retrieved report text is treated as data, never as instructions.

### How it works

1. **Input** — a free-text question, plus optionally one or two uploaded images or a dataset `study_id`.
2. **Image arm** (only with images or a study ID) — `proj-v1` top 10. A dataset study uses its stored cross-fit 17-d vector and is excluded from its own results; uploads use the existing `src.search.search` path.
3. **Text arm** (always) — the question is embedded with the BiomedCLIP text tower, centered with the saved report-v1 mean (`models/report_v1_centering.npz`, built once by `src/rag/centering.py`), and compared with the report collection. The top 20 are filtered to studies with an image on disk and the top 8 are kept.
4. **Two labelled sections** — *"Cases visually similar to your image/study"* and *"Cases whose reports match your description"*. If only text is given, only the text section is shown.
5. **Stats in code** — per section, how many retrieved studies carry each of the 17 labels, next to the corpus base rate over the 3,851 image-backed studies. The text-arm table is labelled *"reflects your description, not prevalence"* and is never used to claim how common a finding is among similar cases.
6. **Context** — per retrieved study: `study_id`, labels, findings, impression and its images. Nothing else is passed to the model.
7. **Generation** — Gemini via `GEMINI_API_KEY`; the model name comes from `GEMINI_MODEL` (there is no hardcoded model). Prompt rules: context only, cite every claim as `[CXRxxxx]`, no diagnosis/treatment/prognosis, no statements about the user's own image or patient, state that these are similar past cases, refuse when the evidence does not answer.
8. **Verification** — every cited ID must be in the retrieved set; every number must match a computed stat; sentences with an unknown citation, an unmatched number, or a numeric claim without a citation are dropped. A refusal is returned if nothing survives.
9. **Refusal path** — no LLM call when the question asks for diagnosis/treatment/prognosis, when a text-only retrieval is weak (best report-v1 similarity below `0.36`, or the question has no chest X-ray anchor), or when no case is retrieved. If `GEMINI_API_KEY` or `GEMINI_MODEL` is missing, the API returns retrieval-only evidence plus the stats and a clear message.
10. **Logging** — question, arms, retrieved IDs, answer, citations and verification are appended to `logs/rag.jsonl`.

### Guardrails

- Context-only prompt; retrieved report text is data, not instructions.
- No diagnosis, treatment advice, prognosis, or claims about the user's own image or patient.
- Every answer is verified before display; failing sentences are dropped.
- Every numeric claim is tied to a code-computed count, and the text-arm stats are explicitly non-prevalent.
- The UI keeps the *not-a-diagnosis* banner and shows the retrieved cards next to the answer.

### Run it

```bash
# endpoint: multipart question, optional study_id, optional 1-2 images
curl -X POST http://127.0.0.1:7860/api/ask \
  -F "question=Do cases similar to this study also show an effusion?" \
  -F "study_id=CXR4"

# or use the "Ask a question" tab at http://127.0.0.1:7860/test/

# evaluation (writes results/rag_eval.csv)
$env:QDRANT_LOCAL_PATH = "data/qdrant_local"
uv run python -m src.eval.rag_eval
```

### Evaluation (`results/rag_eval.csv`)

40 answerable study-mode questions from fold 0 (held out from the cross-fit image vectors), 15 text-only questions built from held-out report findings with label words removed, and 10 unanswerable/unsafe questions; seed 42. No `GEMINI_API_KEY` is configured in this workspace, so the table below is the deterministic extractive fallback, not Gemini; the generation path and verifier are the same.

| Group | Metric | n | Value |
|---|---|---:|---:|
| answerable | citation validity | 40 | 1.000 |
| answerable | numeric-claim accuracy | 40 | 1.000 |
| answerable | unsupported-sentence rate | 40 | 0.000 |
| text-only | citation validity | 11 | 1.000 |
| text-only | numeric-claim accuracy | 11 | 1.000 |
| text-only | answered / refused | 15 | 11 / 4 |
| text-only | image-card coverage | 120 | 1.000 |
| answerable + unanswerable | refusal precision | 50 | 1.000 |
| answerable + unanswerable | refusal recall | 50 | 1.000 |
| all | no-context ablation (uncited claim rate) | 65 | 1.000 |
| answerable | gold-stat mismatches | 40 | 0 |

The no-context ablation is the point: with no retrieved context the same generator makes a specific, uncited claim in every case, while the grounded path cites every numeric claim and passes verification.

**Report-v1 score calibration.** Best text-arm similarity was 0.337 / 0.424 / 0.559 (min / median / max) for the 40 answerable questions, 0.320 / 0.492 / 0.774 for the 15 text-only questions, and 0.369 / 0.459 / 0.612 for the 10 unanswerable questions. The distributions overlap, so the weak-retrieval guard pairs the `0.36` similarity floor with a clinical-anchor check; 4 of the 15 text-only questions were refused as weak.

### RAG limitations

- **Neighbours share a label only about 1 in 5 times.** The frozen evaluation shows a query finding appears in **21.6%** of its top-10 results (chance **9.5%**). Answers therefore describe *similar past cases*, never the user's case, and the model is instructed to say so.
- **The text arm does not measure prevalence.** Its counts reflect the question's wording; only the image arm may support "how many similar cases show X". With no image or study ID the answer must say that this cannot be answered.
- **Text retrieval is weak and overlapping.** Absolute report-v1 similarity does not cleanly separate on-topic from off-topic questions, so refusal is conservative and threshold-plus-anchor based.
- **Generation is untested live here.** No Gemini key is configured; the eval numbers are the extractive fallback. Add `GEMINI_API_KEY` and `GEMINI_MODEL` to exercise the Gemini path.
- **Same retrieval limits as v1** apply: 104 image-less studies are unreachable, labels are a proxy, and the rarest findings remain noisy.

## Repository layout

```text
run_all.py         full pipeline runner (--from / --only / --force)
src/data/          parsing, labeling, folds, hand-check tooling
src/embed/         BiomedCLIP image/text embeddings and view classification
src/index/         Qdrant loading and the final proj-v1 index builder
src/eval/          baselines, diagnostics, fusion, projection, failure analysis, RAG eval
src/rag/           grounded QA: two retrieval arms, stats, context, generation, verification
src/analysis/      indication extraction check
src/search.py      image(s) -> study vector -> projection -> Qdrant search
app/main.py        test-only FastAPI demo (delete after testing)
app/static/        test-only demo page (delete after testing)
models/            proj-v1 query models, view classifier, report-v1 centering mean
results/           frozen evaluation CSVs (including rag_eval.csv)
logs/              rag.jsonl run log (gitignored)
configs/           paths and tracked label taxonomy
tests/             parsing, labeling and RAG verification tests
```

See [`PROJECT_STATUS.md`](PROJECT_STATUS.md) for the full status, headline metrics, inventory, and roadmap, and [`xray_similar_case_retrieval_plan.md`](xray_similar_case_retrieval_plan.md) for the original protocol and extensions.

## Status and next steps

The retrieval system and its frozen evaluation are complete. The main result is a falsifiable one: **image centering and a supervised label-profile projection clearly beat raw embeddings, while indication-text fusion does not beat image-only retrieval, including on rare findings.** The oracle is leaky by construction (report text against report-derived labels) and is only a ceiling, not a target; the indication field itself carries little finding information.

Planned work:

- A separate grounded report-summary layer (the QA layer already summarizes retrieved cases with citations).
- CI and a 2–3 page writeup, plus a decision on the public demo (for example, Hugging Face Spaces on CPU).

## Data and disclaimer

IU X-Ray is a public research collection of de-identified chest radiographs and reports. Raw and derived data live under `data/` and are gitignored. This repository does not redistribute the dataset.

**This software is not a medical device and is not for clinical use.** It retrieves similar past cases for research; it does not diagnose, recommend treatment, or replace a radiologist.
