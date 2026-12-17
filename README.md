# ThoraxRAG

ThoraxRAG is a similar-case retrieval and grounded-QA application for chest radiographs. Given one or two chest X-rays (or an existing study), it retrieves the most similar past IU X-Ray studies and shows their original labels and reports.

## Intended use

ThoraxRAG is intended as a **clinical decision-support tool**: a qualified radiologist or clinician uses it to retrieve visually and textually similar prior cases as a reference while forming their own assessment. It is assistive only — **every output must be reviewed by a human expert**, and the clinician remains responsible for the decision.

It does **not** diagnose, triage, recommend treatment, or replace a radiologist, and it must not be used autonomously or by patients.

> **Current status: not clinically validated and not a cleared medical device.** The system is built on the public IU X-Ray dataset with proxy labels, has no reader study and no regulatory review. The demo deployment has a shared server-side API key, a per-IP query quota and request-id access logging, but **no user accounts**, no clinical audit system and no post-market monitoring. Supervised clinical use is therefore gated on local validation, clinical governance/IRB approval and — where applicable — regulatory clearance (for example FDA 510(k) or EU MDR). Until those are in place, treat it as an evaluation and reference tool.

## What it is

ThoraxRAG is a retrieval pipeline over **IU X-Ray** (Open-i / Indiana University Chest X-ray Collection):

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
- **Single-institution dataset, no clinical validation.** IU X-Ray is one institution and one acquisition era. There is no external validation, no reader study, and no regulatory review; neither **MIMIC-CXR** (credentialed access was not available) nor **ROCOv2** has been used for a cross-dataset check. It is not a cleared medical device, so supervised clinical use remains gated on the validation, governance and clearance steps in *Intended use* (see `Setup_Cloud_Guide.md` §7).
- **Dataset-study queries are projected in-sample in the demo.** The saved query models are trained on all 3,851 indexed studies, so when an existing dataset study is used as the query its 17-d projection is in-sample; the neighbors' indexed vectors are cross-fit, but the query vector is not. Uploaded images are out-of-sample. Dataset-study scores are therefore optimistic relative to the frozen evaluation, which uses per-fold models, and the demo does not yet read the stored cross-fit vector for dataset studies.
- **Only the diagnostics page is test-only.** The product UI at `GET /` and every `/api/*` route (including `GET /api/status`) are the normal product surface. `GET /test/` and `GET /test/health` are the test-only diagnostics surface and return `404` when `ENABLE_TEST_UI=false`. The demo deployment uses a shared server-side API key plus a per-IP query quota (no user accounts); uploads are limited by type, count, size and a decode check. Demo packages are behind the optional `demo` dependency group and are installed with `uv sync --extra demo`; a plain `uv sync` removes them.

## Reproduce

The raw IU X-Ray files are not committed. Place the reports under `data/NLMCXR_reports/ecgen-radiology` and the PNGs under `data/NLMCXR_png` (see [`DATA.md`](DATA.md)), then run from the repository root.

```bash
# 1. Environment
uv sync --dev

# 2. Full pipeline (parse -> folds -> embeddings -> views -> Qdrant -> index -> evaluation)
uv run python run_all.py

# 3. Lint and tests
uv run --with ruff ruff check .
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

### Run the API and product UI

`app/main.py` is the FastAPI service: the product UI at `/` over `src/search.py` and `src/rag/`, a real `/api/*` API, and a separate test-only diagnostics page at `/test/`:

| Route | Surface |
|---|---|
| `GET /` | product UI (built TypeScript app: `app/static/index.html`) |
| `GET /assets/*` | built frontend bundles (JS, CSS, fonts) from `app/static/assets/` |
| `GET /api/status` | index/provider status for the UI footer |
| `GET /api/studies`, `GET /api/studies/{study_id}` | API |
| `POST /api/search/study`, `POST /api/search/images` | API |
| `GET /api/images/{image_id}` | API |
| `POST /api/ask`, `POST /api/ask/stream`, `GET /api/ask/confidence/{job_id}` | API |
| `GET /test/`, `GET /test/health` | test-only diagnostics page (`app/static/test/index.html`) and its diagnostics |

Only the `/test` routes carry `X-Test-Only: true`; `/` and `/api/*` responses do not. `ENABLE_TEST_UI=false` makes `/test`, `/test/` and `/test/health` return `404` while leaving `/` and every `/api/*` route working.

**Demo identity and traceability.** When `APP_API_KEY` is set, `/api/*` and `/test/health` require a matching `X-API-Key`; the browser never sees the key because the Vercel BFF proxy (`api/proxy.js`) injects it server-side and forwards the client IP. There are **no user accounts** — the demo is protected by one shared server-side key plus a per-IP query quota. Expensive retrieval/QA routes are rate-limited per client IP (default 5 queries per 24 h); allowed responses carry `X-RateLimit-Limit/Remaining/Reset` and blocked requests return `429` with `Retry-After`. Every response carries `X-Request-ID` (a valid incoming header is reused, otherwise a new id is generated) and `Server-Timing`. Each non-probe request appends one JSON line to `logs/access.jsonl` (method, path, route template, status, duration, client IP — never query or body text), and `logs/rag.jsonl` records the same `request_id` together with `question_sha256` and `answer_sha256` (raw text only when `RAG_LOG_CONTENT=true`), so an answer can be traced from the response header to both logs without a database.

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

Open <http://127.0.0.1:7860/> for the product UI. The test-only diagnostics page is at <http://127.0.0.1:7860/test/>. Interactive docs are at <http://127.0.0.1:7860/docs>.

The page has three modes:

- **Dataset study** — pick a study ID. The study is excluded from its own results, its dataset labels and report are shown, and each result card highlights the labels it shares with the query study.
- **Upload images** — upload one or two chest X-rays. The upload is embedded and searched only; no labels or probabilities are predicted for it.
- **Ask a question** — ask about similar cases, optionally with a dataset study ID or one or two images. The answer cites retrieved cases as links to their cards, and each retrieved section shows its own label counts next to the corpus base rate. With **Stream answer** checked (the default), the UI consumes `POST /api/ask/stream` and renders the verified answer as tokens arrive; if the stream drops, it falls back to `POST /api/ask`.

Rank is shown prominently on every card. Scores are labeled **similarity in model space, not a probability**. The fixed banner reads: *"ThoraxRAG — clinical decision support. Retrieves similar past cases from IU X-Ray for review by a qualified clinician. It does not diagnose; expert review is required. Labels shown belong to the retrieved cases, not to your image."* The footer shows the active Qdrant target, `index_version`, and the held-out top-10 label-sharing statistic: *"For a query showing finding L, on average 21.6% of the top 10 results also carry L (chance: 9.5%)."* Both percentages are read live from `results/projection.csv`; the footer metadata comes from `GET /api/status`. The dataset-study mode re-projects the query with the all-data model, so its query vector is in-sample; see the limitation above.

The UI is written in TypeScript in `frontend/` (Vite + React 19 + Three.js + GSAP) and built into `app/static/` (`index.html`, `test/index.html`, `assets/`). To rebuild after changing the source:

```bash
cd frontend
npm install
npm run build        # tsc --noEmit && vite build -> app/static/
```

For hot-reload development, run `npm run dev` in `frontend/` (proxies `/api` and `/test/health` to `THORAXRAG_API`, default `http://127.0.0.1:7860`).

The Vercel deployment path (static product UI at `/` + BFF proxy at `/api/*`) is documented in [`Setup_Cloud_Guide.md`](Setup_Cloud_Guide.md). For local verification, `node scripts/proxy_local.mjs` runs the real `api/proxy.js` handler with the `vercel.json` rewrites, and `scripts/e2e_live.py` runs a live HTTP matrix either directly (`--api-key ... --expect-auth --stream`) or through the proxy (`--via-proxy --stream`).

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
2. **Image arm** (only with images or a study ID) — `proj-v1` candidates. A dataset study uses its stored cross-fit 17-d vector and is excluded from its own results; uploads use the existing `src.search.search` path.
3. **Text arm** (always) — the question is embedded with the BiomedCLIP text tower, centered with the saved report-v1 mean (`models/report_v1_centering.npz`, built once by `src/rag/centering.py`), and compared with the report collection.
4. **Reranking (both arms)** — a candidate pool of `RERANK_CANDIDATES` (default 160) is reordered by a cross-encoder before the final top 10 (image) / top 8 (text) are kept. Cohere Rerank (`rerank-v3.5`) is used automatically when `COHERE_API_KEY` is set; otherwise a local `sentence-transformers` cross-encoder runs on CPU. `RERANK_PROVIDER=auto|cohere|local|off` overrides the choice, and if the reranker errors the original semantic order is kept. Cohere calls are batched at its 100-document limit.
5. **Two labelled sections** — *"Cases visually similar to your image/study"* and *"Cases whose reports match your description"*. If only text is given, only the text section is shown.
6. **Stats in code** — per section, how many retrieved studies carry each of the 17 labels, next to the corpus base rate over the 3,851 image-backed studies. The text-arm table is labelled *"reflects your description, not prevalence"* and is never used to claim how common a finding is among similar cases.
7. **Context** — per retrieved study: `study_id`, labels, findings, impression and its images, plus the computed stats. Nothing else is passed to the model.
8. **Generation** - Gemini is the primary LLM and Groq is the fallback; each model name comes from its env variable (`GEMINI_MODEL` / `GROQ_MODEL`), with no hardcoded model. If Gemini is configured but fails, Groq is tried automatically. Groq calls cap total completion tokens (`GROQ_MAX_COMPLETION_TOKENS`, default 768 so it fits the free-tier output limit), use `reasoning_effort=low`, and hide reasoning from the answer; if reasoning consumes the whole budget and returns no text, the call retries once with reasoning disabled. Prompt rules: context only, cite every claim as `[CXRxxxx]`, no diagnosis/treatment/prognosis, no statements about the user's own image or patient, state that these are similar past cases, refuse when the evidence does not answer.
9. **Verification** — every cited ID must be in the retrieved set; every number must match the computed stats **for the finding the sentence names** (so a number that belongs to a different finding cannot validate the claim), and integer counts must match exactly. Sentences with an unknown citation, an unmatched number, a numeric claim without a citation, or unsafe content are dropped. A refusal is returned if nothing survives.
10. **Output safety** — the verifier also drops sentences that give advice or dosing, diagnose/treat/prognose the user or a patient, or make claims about "your X-ray" (a negated disclaimer such as "this is not your X-ray" is kept). This is enforced on the generated text, not only by the prompt, so it holds even if a model ignores the prompt or the evidence contains injected instructions.
11. **Refusal path** - no LLM call when the question asks for diagnosis/treatment/prognosis, when a text-only retrieval is weak (best report-v1 similarity below `0.36`, or the question has no chest X-ray anchor), or when no case is retrieved. If no provider is configured (`GEMINI_API_KEY` + `GEMINI_MODEL`, or `GROQ_API_KEY` + `GROQ_MODEL`), the API returns retrieval-only evidence plus the stats and a clear message.
12. **Per-answer confidence** — every answered response carries a `confidence` object. The production default is `heuristic` (deterministic, from verification and retrieval strength, sub-millisecond). `RAG_CONFIDENCE_MODE=ragas` adds RAGAS **faithfulness + answer relevancy** on the answer and the same evidence the generator saw (retrieved cases and computed stats; BiomedCLIP embeddings), with the heuristic as a fallback. With `RAG_CONFIDENCE_ASYNC=true` (default) the judge runs on a bounded background pool and the response returns immediately with `{"status": "pending", "job_id": ...}`; the UI polls `GET /api/ask/confidence/{job_id}`. `RAG_CONFIDENCE_MAX_WORKERS` / `RAG_CONFIDENCE_MAX_JOBS` bound the pool, and when it is saturated the answer falls back to the heuristic instead of queueing. RAGAS, LangChain and the judge are imported only inside that worker, so the default path never loads them. `off` removes the field.
13. **Logging** — arms, retrieved IDs, citations, verification and confidence are appended to `logs/rag.jsonl` with the request's `request_id` (matching the HTTP access log) plus 16-character `question_sha256` and `answer_sha256` hashes. The raw question and answer are **not** logged by default because a question can contain patient information; set `RAG_LOG_CONTENT=true` to store the text.
14. **Streaming (`POST /api/ask/stream`)** — the same input as `/api/ask`, returned as Server-Sent Events: `sections`, `start`, `token`, `final`, or `error`. Every sentence is verified before it is sent, so a sentence the verifier drops is never shown, and concatenating the `token` payloads reproduces the `final` answer. The product UI consumes this stream by default (with fallback to `POST /api/ask`).

### Guardrails

- Context-only prompt; retrieved report text is data, not instructions.
- No diagnosis, treatment advice, prognosis, or claims about the user's own image or patient.
- Every answer is verified before display; failing sentences are dropped, including sentences the output-safety check rejects.
- Numbers are verified per named finding, and integer counts must match exactly.
- Provider calls have an explicit timeout (`LLM_REQUEST_TIMEOUT_SECONDS`) so a stalled provider cannot hold a worker.
- Every numeric claim is tied to a code-computed count, and the text-arm stats are explicitly non-prevalent.
- The UI keeps the *not-a-diagnosis* banner and shows the retrieved cards next to the answer.

### Run it

```bash
# endpoint: multipart question, optional study_id, optional 1-2 images
curl -X POST http://127.0.0.1:7860/api/ask \
  -F "question=Do cases similar to this study also show an effusion?" \
  -F "study_id=CXR4"

# or use the "Ask a question" tab at http://127.0.0.1:7860/

# stream the same pipeline as Server-Sent Events (used by the product UI by default)
curl -N -X POST http://127.0.0.1:7860/api/ask/stream \
  -F "question=Do cases similar to this study also show an effusion?" \
  -F "study_id=CXR4"

# optional: async RAGAS confidence instead of the fast heuristic default
# RAG_CONFIDENCE_MODE=ragas  RAG_CONFIDENCE_ASYNC=true
# POST /api/ask returns {"confidence": {"status": "pending", "job_id": ...}}
curl http://127.0.0.1:7860/api/ask/confidence/<job_id>

# evaluation (writes results/rag_eval.csv)
$env:QDRANT_LOCAL_PATH = "data/qdrant_local"
uv run python -m src.eval.rag_eval

# whole-system RAGAS evaluation (writes results/ragas_eval.csv)
uv sync --extra ragas
uv run python -m src.eval.ragas_eval --n 10 --provider gemini

# optional: switch both retrieval arms to Cohere Rerank (cloud, no local model)
# COHERE_API_KEY=...   RERANK_PROVIDER=auto   RERANK_CANDIDATES=160
```

`src/eval/ragas_eval.py` is standalone: it calls `src.rag.pipeline.ask` directly and does **not** go through the FastAPI endpoints.

### Evaluation (`results/rag_eval.csv`)

40 answerable study-mode questions from fold 0 (held out from the cross-fit image vectors), 15 text-only questions built from held-out report findings with label words removed, and 10 unanswerable/unsafe questions; seed 42. The committed `results/rag_eval.csv` was produced with the deterministic extractive fallback (provider keys were not configured at the time); rerun `python -m src.eval.rag_eval` with Gemini or Groq configured to measure live LLM answers. The generation path and verifier are the same.

| Group | Metric | n | Value |
|---|---|---:|---:|
| answerable | citation validity | 40 | 1.000 |
| answerable | numeric-claim accuracy | 40 | 1.000 |
| answerable | unsupported-sentence rate | 40 | 0.000 |
| text-only | citation validity | 10 | 1.000 |
| text-only | numeric-claim accuracy | 10 | 1.000 |
| text-only | answered / refused | 15 | 10 / 5 |
| text-only | image-card coverage | 120 | 1.000 |
| answerable + unanswerable | refusal precision | 50 | 1.000 |
| answerable + unanswerable | refusal recall | 50 | 1.000 |
| all | no-context ablation (uncited claim rate) | 65 | 1.000 |
| answerable | gold-stat mismatches | 40 | 0 |

The no-context ablation is the point: with no retrieved context the same generator makes a specific, uncited claim in every case, while the grounded path cites every numeric claim and passes verification.

**Report-v1 score calibration.** After reranking, best text-arm similarity was 0.211 / 0.285 / 0.485 (min / median / max) for the 40 answerable questions, 0.256 / 0.401 / 0.774 for the 15 text-only questions, and 0.242 / 0.294 / 0.439 for the 10 unanswerable questions. The distributions overlap, so the weak-retrieval guard pairs the `0.36` similarity floor with a clinical-anchor check; 5 of the 15 text-only questions were refused as weak.

### Reranking

Both arms retrieve a wider candidate pool and reorder it with a cross-encoder before the final top-k:

- **Cloud first.** With `COHERE_API_KEY` set, `RERANK_PROVIDER=auto` calls Cohere Rerank (`COHERE_RERANK_MODEL`, default `rerank-v3.5`). No local model or GPU is needed, so this is the deployment path. Cohere accepts at most 100 documents per call, so the 160-document pool is scored in two batches and merged by score.
- **Local fallback.** Without a Cohere key, `cross-encoder/ms-marco-MiniLM-L-6-v2` runs on CPU (`RERANK_MODEL` overrides it). `RERANK_PROVIDER=off` disables reranking; if the reranker errors, retrieval keeps its original order.
- **Measured effect.** On six held-out study queries, the mean share of the query's gold label in the returned top 10 was **0.150** without reranking (40 candidates), **0.617** with 40 candidates reranked, **0.767** at 80, and **0.883** at 160. `RERANK_CANDIDATES=160` is the default; this is an internal tuning check on six queries, not the headline retrieval metric.

The image arm scores candidates by their report text against the question (labels included, because the question usually names a finding). The text arm scores findings + impression only, so the reranker judges report wording rather than echoing labels.

### Performance

Measured on the dev box (Ryzen 5 PRO 5650U) for one study-mode query with both arms; single sample, so LLM latency varies. Full numbers are in `results/perf_single_query.json`.

| Configuration | Warm answer | Breakdown |
|---|---:|---|
| **Production default** (`heuristic` confidence, local rerank) | **~13 s** | retrieval ~4.8 s, generation ~8 s, confidence ~0 |
| `ragas` + async (answer only) | ~12–35 s | retrieval ~4 s, generation 8–31 s; confidence pending in the response |
| `ragas` inline (old default) | ~51 s | generation ~8.5 s, RAGAS confidence ~38 s |
| First query in a process (cold) | +~13 s | cross-encoder ~9 s, text tower ~5 s, corpus ~2.4 s |

- Confidence is the one stage that can dominate: RAGAS makes two judge calls plus embeddings (~30–50 s). The default heuristic avoids it entirely; `RAG_CONFIDENCE_MODE=ragas` with `RAG_CONFIDENCE_ASYNC=true` moves it off the response path. Each judge run is bounded by `RAG_CONFIDENCE_TIMEOUT_SECONDS` (default 90); on timeout or error the heuristic is stored instead.
- Local cross-encoder reranking costs ~3.9 s over ~304 candidate documents. Cohere Rerank removes that CPU cost (network latency instead) and needs no local model.
- Background confidence jobs run on a bounded pool (`RAG_CONFIDENCE_MAX_WORKERS`, default 2; `RAG_CONFIDENCE_MAX_JOBS`, default 32) and expire after `RAG_CONFIDENCE_JOB_TTL_SECONDS` (default 900). When the pool is saturated the answer is returned with the heuristic instead of queueing, so a request flood cannot spawn unbounded threads. Jobs are in-memory per process; a multi-worker deployment needs a shared store.
- Outbound LLM calls are capped by `LLM_REQUEST_TIMEOUT_SECONDS` (default 60), so a stalled provider cannot hold a worker thread.
- Retrieval itself is small: stats, context assembly and verification are all under a millisecond.

### RAGAS evaluation (`results/ragas_eval.csv`)

RAGAS is optional (`uv sync --extra ragas`). It powers per-answer confidence when `RAG_CONFIDENCE_MODE=ragas`, and the separate `src/eval/ragas_eval.py` script scores the whole system (retrieval and generation) on a sample: it calls the pipeline directly (no API), then scores

- **retrieval against ground truth**: for each question, whether each returned case really carries the question's dataset label. This gives label precision, hit@k, average precision and label coverage without an LLM judge.
- **generation with RAGAS**: faithfulness, answer relevancy and answer correctness against a **label-grounded reference** built from the dataset labels and computed stats, not from another LLM summary.
- **coverage and verification**: image-card coverage plus the pipeline's own citation/numeric checks.

Every row keeps the question, answer, reference and gold label in the CSV, so a score can be audited rather than trusted.

A 10-question run (6 study-mode, 4 text-only; 9 answered, 1 weak-retrieval refusal; judge and generator Gemini `gemini-3.1-flash-lite`):

| Layer | Metric | Value |
|---|---|---:|
| Retrieval (ground truth) | label precision | 0.7175 |
| Retrieval (ground truth) | hit@k | 1.000 |
| Retrieval (ground truth) | average precision | 0.8691 |
| Retrieval (ground truth) | label coverage | 0.7175 |
| Coverage | image-card coverage | 1.000 |
| Generation | faithfulness | 0.8784 |
| Generation | answer relevancy | 0.6901 |
| Generation | answer correctness | 0.7193 |
| Verification | citation validity | 1.000 |
| Verification | numeric claims / correct | 6.33 / 5.89 |
| Verification | dropped sentences per answer | 0.10 |

Retrieval ground truth is the strict part: for the six study-mode questions, five had precision 1.000 (all ten returned cases carried the gold label); the exception was the generic "which findings" question (0.300), where a neighbour set is not expected to be single-label. The text-only group includes one description whose source label differs from the finding its wording expresses, so its reference and its gold-label metric can diverge; the CSV keeps both.

```bash
uv sync --extra ragas
$env:QDRANT_LOCAL_PATH = "data/qdrant_local"
uv run python -m src.eval.ragas_eval --n 10 --provider gemini   # or --provider groq
```

`--provider` selects the judge only; answers use the pipeline's normal Gemini → Groq fallback. The committed CSV above was run with `GEMINI_MODEL=gemini-3.1-flash-lite` because the configured `gemini-3.5-flash-lite` hit its free-tier daily quota mid-run; the code has no model default, so switching back is an env change. Groq judges use a 200-token cap and two workers so a run fits the free-tier output-tokens-per-minute limit.

### RAG limitations

- **Neighbours share a label only about 1 in 5 times.** The frozen evaluation shows a query finding appears in **21.6%** of its top-10 results (chance **9.5%**). Answers therefore describe *similar past cases*, never the user's case, and the model is instructed to say so.
- **The text arm does not measure prevalence.** Its counts reflect the question's wording; only the image arm may support "how many similar cases show X". With no image or study ID the answer must say that this cannot be answered.
- **Text retrieval is weak and overlapping.** Absolute report-v1 similarity does not cleanly separate on-topic from off-topic questions, so refusal is conservative and threshold-plus-anchor based; 5 of 15 text-only eval questions were refused.
- **Reranking is question-aware.** The image arm's order is reordered by report text against the question, so the returned ten are "visually similar candidates that also match the question", not a pure image-space top 10. Without `COHERE_API_KEY` the local cross-encoder runs on CPU and adds roughly a second of latency per arm. The Cohere path is implemented and unit-tested for batching, but has not been exercised against a live Cohere key in this environment.
- **Generation was tested live with both Gemini and Groq.** The committed `results/rag_eval.csv` remains the deterministic extractive-fallback run so it is reproducible without API keys; `results/ragas_eval.csv` is the live 10-question run. Groq uses `reasoning_effort=low` and a 768-token completion cap (free-tier output limit); if reasoning consumes the budget it retries with reasoning disabled.
- **Same retrieval limits as v1** apply: 104 image-less studies are unreachable, labels are a proxy, and the rarest findings remain noisy.
- **RAGAS and the confidence score are LLM judgements, not ground truth.** The production default is the deterministic heuristic (verification + retrieval strength); it is cheap but not a clinical correctness measure. RAGAS faithfulness, answer relevancy and answer correctness are produced by an LLM judge; they measure grounding and agreement with the label-grounded reference, not clinical correctness. The committed RAGAS table is a 10-question sample judged by `gemini-3.1-flash-lite`, so treat it as directional rather than a benchmark. Async confidence jobs are boundedly pooled per process and expire after 15 minutes.
- **Text-only references use the dominant retrieved label.** A text-only question has no external gold label (only its source study does), so its ideal answer is grounded in the most frequent label among the report-matched cases. The `gold_label` column still records the source study's label, which is why the two can differ for a description that names another finding.
- **Streaming has no resume/cancel.** The product UI consumes `POST /api/ask/stream` by default and falls back to `POST /api/ask` if the stream drops; each sentence is verified before it is sent. API clients can still call `POST /api/ask` directly.

## Repository layout

```text
run_all.py         full pipeline runner (--from / --only / --force)
src/data/          parsing, labeling, folds, hand-check tooling
src/embed/         BiomedCLIP image/text embeddings and view classification
src/index/         Qdrant loading and the final proj-v1 index builder
src/eval/          baselines, diagnostics, fusion, projection, failure analysis, RAG + RAGAS eval
src/rag/           grounded QA: retrieval arms, stats, context, generation, verification, confidence
src/analysis/      indication extraction check
src/search.py      image(s) -> study vector -> projection -> Qdrant search
app/main.py        FastAPI service: product UI at /, /api/* routes, test-only /test/ and /test/health
app/security.py    shared API-key check + per-IP rate limiting (demo identity, no accounts)
app/observability.py structured JSONL access log (logs/access.jsonl) with request_id
frontend/          TypeScript source (Vite + React 19 + Three.js + GSAP); builds into app/static/
app/static/        built UI: index.html at /, test/index.html at /test/, hashed assets/ bundles
src/trace.py       request-id context shared by the API and the RAG audit log
api/proxy.js       Vercel BFF proxy: allow-listed api/* targets, server-side key, SSE pass-through
vercel.json        Vercel rewrites (/, /assets/*, /api/*) and security headers
scripts/           e2e_live.py live HTTP matrix; proxy_local.mjs local Vercel-like proxy harness
models/            proj-v1 query models, view classifier, report-v1 centering mean
results/           frozen evaluation CSVs (including rag_eval.csv, ragas_eval.csv)
logs/              rag.jsonl + access.jsonl (gitignored; raw content opt-in)
configs/           paths and tracked label taxonomy
tests/             parsing, labeling, RAG, API, in-process E2E and proxy tests
.github/workflows/ CI: ruff + pytest (including E2E), frontend typecheck/build, and Node proxy tests
```

See [`PROJECT_STATUS.md`](PROJECT_STATUS.md) for the full status, headline metrics, inventory, and roadmap, and [`xray_similar_case_retrieval_plan.md`](xray_similar_case_retrieval_plan.md) for the original protocol and extensions.

## Status and next steps

The retrieval system and its frozen evaluation are complete. The main result is a falsifiable one: **image centering and a supervised label-profile projection clearly beat raw embeddings, while indication-text fusion does not beat image-only retrieval, including on rare findings.** The oracle is leaky by construction (report text against report-derived labels) and is only a ceiling, not a target; the indication field itself carries little finding information.

Planned work:

- A 2–3 page writeup and figures covering the frozen evaluation, the RAG layer and the limitations.
- Deploy the guided Vercel + FastAPI Cloud stack (see `Setup_Cloud_Guide.md`). The proxy and backend paths were verified locally, but no live cloud deployment was performed in this workspace.
- Cross-dataset validation (MIMIC-CXR once credentialed access is available, ROCOv2) and the clinical governance gate — local validation, reader study, IRB/clinical governance approval and regulatory clearance — before any supervised clinical use.
- User accounts are intentionally out of scope for the demo (shared server-side key + per-IP quota); a clinical deployment needs an identity, role and clinical-audit layer. A shared confidence-job store is likewise needed only for multi-worker RAGAS-async deployments.

## Data and disclaimer

IU X-Ray is a public research collection of de-identified chest radiographs and reports. Raw and derived data live under `data/` and are gitignored. This repository does not redistribute the dataset.

**Intended for supervised clinical assistance, not autonomous use.** ThoraxRAG is a decision-support tool for qualified clinicians: it retrieves similar past cases as a reference and does not diagnose, recommend treatment, or replace a radiologist. Every output requires expert review. It is not a cleared medical device — clinical use requires local validation, clinical governance approval and, where applicable, regulatory clearance.
