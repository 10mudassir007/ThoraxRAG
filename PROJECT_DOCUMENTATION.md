# ThoraxRAG — Project Documentation

**Snapshot date:** 2026-12-16  
**Repository:** `D:\Portfolio\medRAG` (project name: **ThoraxRAG**)  
**Document scope:** what the project is, how every part works, what is implemented, how to run and evaluate it, and what the current boundaries are.

> **Clinical boundary:** ThoraxRAG is an assistive clinical decision-support prototype, not a cleared medical device. It retrieves similar past IU X-Ray cases and produces grounded summaries for review by a qualified clinician. It does **not** diagnose, triage, recommend treatment, or replace a radiologist. It has no clinical validation, reader study, IRB/governance approval, or regulatory clearance.

---

## 1. Executive summary

ThoraxRAG is a **similar-case retrieval and grounded question-answering system** for chest radiographs, built over the public **IU X-Ray / Open-i** collection.

Given one or two chest X-rays, or an existing dataset study, it:

1. Embeds images with **BiomedCLIP** (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`, 512-d).
2. Forms a study vector by averaging and renormalizing the image embeddings.
3. Mean-centers the vector and projects it through 17 per-label logistic-regression models into a **17-d label profile (`proj-v1`)**.
4. Searches the `studies_proj` Qdrant collection by cosine similarity.
5. Shows the retrieved studies with their dataset labels, reports, images, and shared-label highlights.

The RAG extension additionally:

- embeds the user's question with the BiomedCLIP text tower and searches the `report-v1` collection;
- optionally fuses/combines an image arm (dataset study or uploads) with a text arm as two separately labelled sections;
- reranks both arms with a cross-encoder;
- computes label counts and corpus base rates in code;
- generates an answer with Gemini (primary) or Groq (fallback), or returns retrieval-only evidence if no provider is configured;
- verifies every citation, number, and safety constraint before returning or streaming the answer;
- supports SSE streaming, heuristic or async RAGAS confidence, request-id tracing, and privacy-preserving logs.

### Corpus and index at a glance

| Item | Value |
|---|---:|
| Studies in IU X-Ray tables | **3,955** |
| Images in IU X-Ray tables | **7,470** |
| Image-backed studies indexed in `proj-v1` | **3,851** |
| Studies with no image on disk (excluded) | **104** |
| Tracked labels | **17** |
| Image embeddings | 512-d BiomedCLIP, 234 resumable `.npy` batches |
| `images` Qdrant collection | 7,470 points, 512-d cosine |
| `indication` Qdrant collection | 2,112 points, 512-d cosine |
| `report` Qdrant collection | 3,955 points, 512-d cosine |
| `studies_proj` Qdrant collection | 3,851 points, 17-d cosine, `proj-v1` |
| Folds (study-grouped) | 0: 792, 1: 768, 2: 794, 3: 805, 4: 796 |

### Headline finding

On the frozen evaluation protocol (3,851 image-backed studies, 17 tracked findings, macro averages, 1,000-resample bootstrap 95% CIs):

| System | Macro P@10 | Rarest-8 P@10 |
|---|---:|---:|
| Chance (label prevalence) | 9.52% | 4.93% |
| Raw BiomedCLIP embeddings | 12.29% | 5.75% |
| Mean-centered embeddings | 18.49% | 11.23% |
| **Centered + supervised 17-d projection (`proj-v1`)** | **21.60%** | **14.30%** |
| Centered image + indication-text fusion | 18.55% | 11.15% |
| ORACLE (leaky ceiling, not achievable) | 25.99% | 16.80% |

The main positive results are **mean centering** and the **supervised 17-d label-profile projection**. Indication-text fusion adds only **+0.00056 macro MAP** over the full corpus and does not help rare findings.

---

## 2. Intended use and clinical boundary

- **Intended user:** qualified radiologist or clinician using similar prior cases as a reference while forming their own assessment.
- **Intended use:** clinical decision support / reference retrieval, with human review of every output.
- **Out of scope:** diagnosis, triage, treatment recommendations, prognosis, autonomous use, patient-facing use.
- **Deployment gate before supervised clinical use:** local validation, reader study or equivalent evidence, clinical governance/IRB and privacy approval, and regulatory clearance where applicable (for example FDA 510(k) or EU MDR).
- **Current identity/security model:** single shared server-side API key injected by a Vercel BFF proxy plus per-IP rate limiting. There are no user accounts, roles, login, or clinical audit system.

---

## 3. System architecture

### 3.1 High-level view

```text
IU X-Ray XML reports + PNG images
        │
        ├── parse_reports ──► data/processed/studies.parquet + images.parquet
        ├── labeler ────────► 17 tracked labels (MeSH + negation-aware text rules)
        ├── make_folds ─────► data/processed/folds.csv (5 study-grouped folds)
        ├── embed_images ───► data/embeddings/images_batch_*.npy (512-d)
        ├── embed_text ─────► data/embeddings/text/{indication,report}/
        ├── classify_views ─► image_views.csv + models/view_classifier.*
        └── load_qdrant ────► Qdrant collections: images, indication, report
                                      │
                                      └── build_final_index
                                            ├── centering mean + cross-fit 17-d vectors
                                            ├── models/studies_proj.joblib + .json
                                            └── Qdrant collection studies_proj (3,851 × 17-d)

Evaluation:
  run_baselines → diagnostics → run_fusion → run_projection
  → failure_analysis → indication_check
  → rag_eval → ragas_eval (optional, out-of-band)

Serving:
  Browser (React/Vite UI at /)
        │  same-origin /api/* (local FastAPI, or Vercel BFF proxy in cloud)
        ▼
  FastAPI app/main.py
        ├── src/search.py       ──► proj-v1 query → Qdrant studies_proj
        ├── src/rag/            ──► image arm + text arm → rerank → stats → LLM → verify
        ├── app/security.py     ──► API key + per-IP quota (in-memory or Upstash)
        └── app/observability.py──► request-id + JSONL access log
```

### 3.2 Final retrieval path (`proj-v1`)

```text
query image(s)
  → BiomedCLIP image encoder (CPU)
  → L2-normalize each image embedding
  → study vector = L2-normalize(mean of image embeddings)
  → subtract saved all-image centering mean μ (512-d, mean over all 7,470 images)
  → L2-normalize centered vector
  → 17 per-label logistic-regression logits
       (C=1.0, class_weight="balanced", max_iter=2000, random_state=42)
  → L2-normalize 17-d logit vector
  → cosine search in Qdrant `studies_proj`
  → optional exclude_study_id filter for dataset-study queries
```

Important details:

- **Index vectors are cross-fitted:** each indexed study's 17-d vector comes from models trained on the other four of the five folds.
- **Query models in `models/studies_proj.joblib` are trained on all 3,851 indexed studies** and include the centering mean, label names, sklearn version (`1.8.0`), and `index_version = "proj-v1"`.
- **Point IDs** are deterministic UUIDv5 values (`medrag:studies_proj:<study_id>`); payload includes `study_id`, `fold`, `labels`, `findings`, `impression`.
- **Query labels are never predicted for uploaded images.** Result-card labels belong to the retrieved studies. When the query is an existing dataset study, its dataset labels are shown for comparison and shared labels are highlighted.
- **In-sample caveat for search/study:** `POST /api/search/study` re-embeds and projects the dataset study through the all-data query bundle, so its query vector is in-sample. The RAG image arm for a dataset `study_id` instead reads that study's stored cross-fit 17-d vector from Qdrant (and excludes the query study from neighbours).

### 3.3 Qdrant target resolution

`src/index/load_qdrant.py:resolve_targets()` resolves connection targets from environment variables:

- `QDRANT_LOCAL_PATH` → embedded local store at that path.
- Otherwise `QDRANT_URL` (default `http://localhost:6333`) + optional `QDRANT_API_KEY`.
- Optional cloud target `QDRANT_CLOUD_URL` + `QDRANT_CLOUD_API_KEY` when the cloud URL is set.
- `QDRANT_PRIORITY=local` (default) tries local first, then cloud; `cloud` reverses the order.
- The first reachable target wins; errors from all targets are aggregated if none connect.

The committed/working local store is `data/qdrant_local/` (embedded Qdrant, gitignored). Cloud loading and retrieval have **not** been validated against a real Qdrant Cloud cluster in this workspace.

### 3.4 RAG pipeline (`src/rag/`)

1. **Input validation / refusal** — non-empty question; optional dataset `study_id` and/or up to two images; unsafe diagnosis/treatment/prognosis/patient-specific questions are refused before retrieval/LLM.
2. **Image arm (optional)** — dataset study uses stored cross-fit vector from `studies_proj` and excludes itself; uploaded images use `src.search.search`. Candidate pool is reranked, then top 10 are kept.
3. **Text arm (always)** — question embedded with BiomedCLIP text tower, centered with saved `report-v1` mean (`models/report_v1_centering.npz`), compared against the `report` collection restricted to image-backed studies. Candidate pool is reranked, then top 8 are kept.
4. **Reranking** — candidate pool size `RERANK_CANDIDATES` (default 160, min 10). `RERANK_PROVIDER=auto` uses Cohere when `COHERE_API_KEY` is set, otherwise the local cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`; `cohere`, `local`, `off` override. Cohere batches at 100 documents. Reranker errors preserve semantic order.
   - Image arm candidate text includes labels + findings + impression; text arm candidate text uses findings + impression only.
5. **Computed statistics** — per section label counts and corpus base rates over the 3,851 image-backed studies. Text-arm stats are explicitly labelled as reflecting the question wording, not prevalence.
6. **Grounded context** — retrieved study IDs, labels, findings, impression, images, and computed stats only. Retrieved report text is treated as data, never instructions.
7. **Generation** — Gemini primary, Groq fallback; model names must come from `GEMINI_MODEL` / `GROQ_MODEL` (no hardcoded default). Prompt requires context-only answers, `[CXRxxxx]` citations, no diagnosis/treatment/prognosis or patient-specific claims, and a "similar past cases, not your case" statement.
8. **Verification (`src/rag/verify.py`)** — every citation must be in the retrieved set; every numeric claim must match code-computed stats; numbers are scoped to the finding named in the sentence; integer counts must match exactly; numeric claims need citations; unsafe output / advice / dosing / patient attribution is dropped. Sentences failing checks are removed; a refusal is returned if nothing survives.
9. **Weak/refusal paths** — no LLM call for unsafe questions, weak text-only retrieval (best report-v1 similarity below 0.36, or no chest X-ray clinical anchor), or no retrieved cases. Missing provider credentials return retrieval-only evidence with stats.
10. **Confidence** — every answered response has a `confidence` object:
    - default `RAG_CONFIDENCE_MODE=heuristic`: deterministic, based on verification and retrieval strength, sub-millisecond;
    - `ragas`: optional RAGAS faithfulness + answer relevancy on the same evidence, using heuristic fallback on error/timeout; async by default (`RAG_CONFIDENCE_ASYNC=true`), returning `{"status":"pending","job_id":...}` and polled via `GET /api/ask/confidence/{job_id}`;
    - `off`: removes confidence.
    - Background jobs run on a bounded in-process pool (`RAG_CONFIDENCE_MAX_WORKERS=2`, `RAG_CONFIDENCE_MAX_JOBS=32`), TTL 900 s, timeout 90 s; saturated requests fall back to heuristic. Jobs are per-process and not shared across workers.
11. **Streaming** — `POST /api/ask/stream` emits SSE events `sections`, `start`, `token`, `final`, `error`. Each sentence is verified before being sent; concatenated `token` payloads reproduce `final.answer`.
12. **Logging** — `logs/rag.jsonl` records request_id, question/answer SHA-256 hashes (16-char prefix), retrieved IDs, verification, confidence, generator, status; raw question/answer only if `RAG_LOG_CONTENT=true`. `logs/access.jsonl` records request metadata without query/body text.

---

## 4. Data, labels, and artifacts

### 4.1 Data source and layout

Raw IU X-Ray files are **not committed** and live under gitignored `data/`:

```text
data/
  NLMCXR_reports/ecgen-radiology/   # 3,955 XML reports
  NLMCXR_png/                       # 7,470 PNG images (plus directory/file count nuance)
  NLMCXR_png.tgz                    # downloaded archive (~1.3 GB), unused at runtime
  NLMCXR_reports.tgz                # downloaded archive (~1.1 MB), unused at runtime
  processed/
    studies.parquet                 # 3,955 × 7: study_id, indication, comparison,
                                    #   findings, impression, mesh_tags, image_ids
    images.parquet                  # 7,470 × 4: image_id, study_id, file_path, file_exists
    folds.csv                       # study_id, fold (5 folds)
    image_views.csv                 # image_id, study_id, view, margin
    image_views_zeroshot.csv        # zero-shot view scores/table (intermediate retained)
  embeddings/
    images_batch_XXXX.npy / _ids.txt # 234 batches + 234 id files, 512-d image embeddings
    text/indication/                 # embeddings.npy, has_indication.parquet, index.parquet, meta.json
    text/report/                     # embeddings.npy, index.parquet, meta.json
  qdrant_local/                     # embedded Qdrant store (4 collections, ~71 MB)
```

### 4.2 Label taxonomy

There are **17 tracked labels**:

`atelectasis`, `calcified_granuloma`, `cardiomegaly`, `degenerative_spine`, `edema_congestion`, `hyperinflation_emphysema`, `hypoinflation`, `interstitial_opacity`, `medical_device`, `nodule_mass`, `normal`, `opacity_consolidation`, `other_abnormal`, `pleural_effusion_or_blunting`, `scarring_fibrosis`, `tortuous_aorta`, `vascular_calcification`.

- 15 are tracked finding buckets mapped from MeSH terms plus negation-aware text rules; `normal` and `other_abnormal` are explicit fallback buckets with no MeSH mapping.
- Labeling is in `src/data/labeler.py` (564 lines): additive MeSH + text rules, clause negation handling, special rules for devices, calcification/granuloma distinctions, nipple shadows, hedges, and dataset-specific traps.
- Label precision has **not been measured**; no filled sample is committed.
- Frontal/lateral views come from `src/embed/classify_views.py`: zero-shot BiomedCLIP agreement with filename suffix convention, then a logistic head trained on agreeing images (`n_train=5233`), with a one-frontal/one-lateral constraint for two-image studies. No human view-accuracy number is reported.

### 4.3 Text availability

- `indication`: 2,112 studies have a usable indication (at least three content words after removing age/gender boilerplate, digits, punctuation); 1,843 studies do not.
- `report`: 3,955 studies embedded from findings + impression text.
- `models/report_v1_centering.npz`: saved 512-d centering mean for report embeddings, built once by `src/rag/centering.py` and loaded, never recomputed at query time.

### 4.4 Models

| File | Role |
|---|---|
| `models/studies_proj.joblib` | Query bundle for `proj-v1`: 17 logistic models, 512-d centering mean, label names, sklearn version, index version |
| `models/studies_proj.json` | Human-readable `proj-v1` metadata (corpus counts, probe config, labels, cross-fit note) |
| `models/view_classifier.joblib` | Frontal/lateral classifier |
| `models/view_classifier.json` | View classifier metadata (`n_train=5233`, label order, sklearn version) |
| `models/report_v1_centering.npz` | Report-v1 centering mean for RAG text arm |

### 4.5 Qdrant collections (local `data/qdrant_local`)

| Collection | Dim | Points | Metadata / notes |
|---|---:|---:|---|
| `images` | 512 | 7,470 | `images-v1` + view classifier metadata; cosine |
| `indication` | 512 | 2,112 | `indication-v1`; cosine |
| `report` | 512 | 3,955 | `report-v1`; cosine |
| `studies_proj` | 17 | 3,851 | `proj-v1`; cross-fit vectors; cosine; source_studies_total=3955, without_images=104 |

---

## 5. Codebase and component map

### 5.1 Python source (`src/`)

| Path | Responsibility |
|---|---|
| `src/data/parse_reports.py` | Parse IU X-Ray XML into cleaned text and `studies.parquet` / `images.parquet`; sanity counts |
| `src/data/labeler.py` | Negation-aware MeSH + text labeler producing `labels`, `mesh_labels`, `text_labels` |
| `src/data/make_folds.py` | Greedy multilabel-stratified 5 study-level folds; indication summary helpers |
| `src/data/build_hand_check.py` | Build 51-row stratified manual label-precision checklist |
| `src/data/score_hand_check.py` | Score a filled hand-check CSV (overall/by source/hedged precision) |
| `src/embed/embed_images.py` | Resumable CPU BiomedCLIP image embedding batches, L2-normalized |
| `src/embed/embed_text.py` | CPU BiomedCLIP embeddings for indication and report text; usable-indication filtering |
| `src/embed/classify_views.py` | Zero-shot view scoring, classifier training, pair constraints, view artifacts |
| `src/index/load_qdrant.py` | Target resolution, deterministic IDs, collection creation, upsert for images/indication/report |
| `src/index/build_final_index.py` | Build `proj-v1`: centering, cross-fit logits, query models, `studies_proj` collection |
| `src/search.py` | Query embedding/centering/projection and cosine search; CLI (`python -m src.search`) |
| `src/eval/run_baselines.py` | Leave-fold-out image vs text baselines, bootstrap CIs |
| `src/eval/diagnostics.py` | Centering, view matching, linear probe, AUC diagnostics |
| `src/eval/run_fusion.py` | Image + text z-score fusion, alpha sensitivity, oracle, paired bootstrap deltas |
| `src/eval/run_projection.py` | Whitening and supervised label-projection ablations |
| `src/eval/failure_analysis.py` | Failure composition, normal removal, MeSH-only robustness, sampled rare-label failures |
| `src/eval/rag_eval.py` | Grounded QA metrics: citations, numbers, refusal, ablation, template fallback |
| `src/eval/ragas_eval.py` | Standalone whole-system retrieval-ground-truth + RAGAS evaluation (calls pipeline directly) |
| `src/eval/score_view_classifier.py` | Sample/score the 100-image human view-label checklist |
| `src/analysis/indication_check.py` | Check indication-text association/lift for each label |
| `src/rag/config.py` | Env config, paths, retrieval sizes, guardrail constants, unsafe patterns |
| `src/rag/corpus.py` | One loader for study metadata, labels, reports, images, sorted IDs |
| `src/rag/centering.py` | Load/build report-v1 centering mean |
| `src/rag/embeddings.py` | LangChain-compatible wrapper around the project's BiomedCLIP text tower |
| `src/rag/retrieval.py` | Image arm (`proj-v1`) and text arm (`report-v1`) + rerank application |
| `src/rag/rerank.py` | Cohere cloud reranker or local cross-encoder; status reporting |
| `src/rag/stats.py` | Per-section label statistics, corpus base rates, number ledgers |
| `src/rag/context.py` | Build the restricted context and prompt passed to the generator |
| `src/rag/generate.py` | Gemini/Groq non-streaming and streaming generation, fallback, template extraction |
| `src/rag/verify.py` | Citation/number/finding-scope verification and output-safety filtering |
| `src/rag/confidence.py` | Heuristic confidence and optional RAGAS confidence |
| `src/rag/jobs.py` | Bounded in-process background jobs for async confidence |
| `src/rag/judge.py` | LangChain chat models used as RAGAS judges |
| `src/rag/pipeline.py` | `ask()` / `ask_stream()` end-to-end grounding pipeline and logging |
| `src/trace.py` | Request-id context shared by API and RAG logging |

### 5.2 FastAPI service (`app/`)

`app/main.py` is the FastAPI application:

- Lifespan loads metadata/corpus, projection bundle, BiomedCLIP encoder, and Qdrant once; logs ready time and collection/dropdown consistency.
- Serves the product UI from `app/static/index.html`, test-only diagnostics from `app/static/test/index.html`, and hashed bundles from `app/static/assets` at `/assets`.
- Mounts CORS only when `CORS_ORIGINS` is non-empty.
- Middleware attaches `X-Request-ID` and `Server-Timing`, logs non-probe requests to `logs/access.jsonl`, and adds `X-Test-Only: true` only to `/test`, `/test/`, `/test/health`.
- Uploads: 1–2 images, allowed suffixes `.png/.jpg/.jpeg/.bmp/.tif/.tiff`, max 20 MB each, non-empty, Pillow decode verification; temp files are removed after request/stream.

**Routes:**

| Method & path | Surface | Protection / purpose |
|---|---|---|
| `GET /` | Product UI | Public; returns built `app/static/index.html` |
| `GET /assets/*` | Built JS/CSS/fonts | Static mount if `app/static/assets` exists |
| `GET /healthz` | Liveness probe | Public; `{"status":"ok"}` |
| `GET /test` → `/test/` | Test-only diagnostics | Redirect; 404 if `ENABLE_TEST_UI=false` |
| `GET /test/` | Test-only diagnostics page | Static test HTML; 404 if disabled; `X-Test-Only: true` |
| `GET /test/health` | Test-only index/provider diagnostics | API key; 404 if disabled; `X-Test-Only: true` |
| `GET /api/status` | Product footer metadata | API key; Qdrant target, index version, counts, label share, RAG config/status |
| `GET /api/studies` | Dataset study list | API key; only studies with images (3,851), counts |
| `GET /api/studies/{study_id}` | Query-study metadata | API key; labels, report, images; 404 if no images |
| `POST /api/search/study` | Similar-study search | API key + rate limit; JSON `{study_id, k}` (k 1–50), self-excluded |
| `POST /api/search/images` | Upload search | API key + rate limit; multipart 1–2 files + form `k` |
| `POST /api/ask` | Grounded QA | API key + rate limit; multipart `question`, optional `study_id`, optional 1–2 images |
| `POST /api/ask/stream` | Grounded QA as SSE | API key + rate limit; same inputs; event stream |
| `GET /api/ask/confidence/{job_id}` | Poll async confidence job | API key; 404 if unknown/expired |
| `GET /api/images/{image_id}` | Serve dataset image | API key; path restricted under `data/`; private cache 1 h |
| `GET /favicon.ico` | Inline icon convenience | 204 |

`app/security.py` implements API-key verification (`APP_API_KEY`, `REQUIRE_API_KEY`, `TRUST_PROXY_HEADERS`), client IP extraction, CORS parsing, startup validation, in-memory or Upstash Redis REST per-IP rate limiting (default 5 queries / 86,400 s, `RATE_LIMIT_ENABLED`, `RATE_LIMIT_QUERIES`, `RATE_LIMIT_WINDOW_SECONDS`), `X-RateLimit-Limit/Remaining/Reset` on successful limited requests, and `429` + `Retry-After` when blocked.

`app/observability.py` writes structured JSONL access records with `request_id`, method, path, route template, status, duration, client IP, timestamp—never query/body text.

### 5.3 Frontend (`frontend/` → `app/static/`)

- **Stack:** TypeScript, React 19, Vite 8, Three.js, GSAP (`@gsap/react`), lucide-react, Geologica variable font. Scripts: `dev`, `build` (`tsc --noEmit && vite build`), `typecheck`, `preview`.
- **Build output:** Vite multi-page app with `outDir=../app/static`, `emptyOutDir=true`; inputs `index.html` (product) and `test/index.html` (diagnostics). Produces `app/static/index.html`, `app/static/test/index.html`, and `app/static/assets/*`.
- **Dev proxy:** `/api` and `/test/health` proxy to `THORAXRAG_API` (default `http://127.0.0.1:7860`).

| Frontend path | Role |
|---|---|
| `frontend/src/main.tsx`, `App.tsx` | Boot, fetch `/api/status` + `/api/studies`, loading/error states, page shell |
| `components/Hero.tsx`, `ProjectionField.tsx` | Landing hero with Three.js 17-label vantage point cloud; reduced-motion still frame; pointer/scroll motion |
| `components/Workbench.tsx` | Main three-mode workbench: Dataset study / Upload images / Ask a question; streaming Ask toggle, UI state, request cancellation |
| `components/QueryPanel.tsx` | Dataset study picker and upload slots (frontal/lateral previews) |
| `components/Cases.tsx` | Search-result cards (rank, similarity, shared labels, report excerpt) |
| `components/AskAnswer.tsx` | Streaming answer, citations, confidence line, RAG sections/evidence cards |
| `components/WorkbenchField.tsx` | Interactive workbench visual field |
| `components/AmbientField.tsx` | Background ambient canvas |
| `components/SiteHeader.tsx`, `ScrollProgress.tsx`, `Footer.tsx`, `ui.tsx` | Header/brand, scroll indicator, footer from status, shared UI bits |
| `hooks/useMagneticButtons.ts` | Pointer micro-interaction |
| `lib/api.ts` | Typed fetch wrapper, error handling, rate-limit metadata, SSE reader |
| `lib/types.ts`, `format.ts`, `motion.ts` | API types, formatting, GSAP/reduced-motion helpers |
| `styles/tokens.css`, `base.css`, `app.css` | Design tokens, base styles, product layout |
| `test/DiagnosticsApp.tsx`, `test/main.tsx`, `styles/diagnostics.css` | Test-only diagnostics page served at `/test/` |

The product UI shows rank prominently, labels similarity as model-space similarity (not probability), displays the fixed clinical decision-support banner, highlights shared labels for dataset-study queries, and displays held-out label-sharing statistics read live from `results/projection.csv` via `/api/status`.

### 5.4 Deployment and proxy

- `api/proxy.js`: Vercel Node serverless BFF. Allows only `GET/POST/HEAD` and target pattern `^api/[a-zA-Z0-9_.\-\/]+$`; rejects `test/...`, traversal, and unsupported methods; injects `BACKEND_API_KEY` server-side; forwards/returns `X-Request-ID`, rate-limit headers, and SSE chunks; `maxDuration: 60`; returns 500 on missing env, 502 on unreachable upstream.
- `vercel.json`: rewrites `/` → `/app/static/index.html`, `/assets/(.*)` → `/app/static/assets/$1`, `/api/(.*)` → `/api/proxy?target=api/$1`; security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`). No `/test*` rewrite.
- `scripts/proxy_local.mjs`: local Vercel-like harness executing the real proxy handler with rewrites.
- `scripts/e2e_live.py`: live HTTP E2E matrix against a running backend directly or via proxy (auth, streams, headers, etc.).

> **Repository-state caveat:** see `REPOSITORY_AUDIT_REPORT.md`. In the current working tree, `app/static/assets/` is gitignored, `frontend/` is untracked, and `Setup_Cloud_Guide.md` currently describes the frontend as prebuilt/committed. That mismatch must be resolved before deploying from a clean clone.

### 5.5 Pipeline runner and tests

- `run_all.py` runs 13 steps in order: `parse_reports`, `make_folds`, `embed_images`, `embed_text`, `classify_views`, `load_qdrant`, `build_final_index`, `run_baselines`, `diagnostics`, `run_fusion`, `run_projection`, `failure_analysis`, `indication_check`. It skips a step when expected outputs exist (or Qdrant collections are present), prints timing, stops on first failure, and supports `--from`, `--only`, `--force`. RAG evaluations, hand-check, and view-check are out-of-band commands.
- `tests/`: `test_parse_reports.py` (2), `test_labeler.py` (8), `test_hand_check.py` (2), `test_embed_images.py` (1), `test_rag.py` (48), `test_api.py` (10), `test_e2e.py` (10), plus `tests/proxy.test.mjs` (5 Node tests). The Python suite is 81 tests; E2E drives the real FastAPI app over HTTP with stubbed heavy ML components.

---

## 6. Configuration reference

`.env` is local and gitignored; `.env.example` is the template. Key groups:

| Group | Variables | Notes |
|---|---|---|
| Qdrant | `QDRANT_LOCAL_PATH`, `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_CLOUD_URL`, `QDRANT_CLOUD_API_KEY`, `QDRANT_PRIORITY` | Embedded local path or local/cloud URL; cloud priority optional |
| LLM generation | `GEMINI_API_KEY`, `GEMINI_MODEL`, `GROQ_API_KEY`, `GROQ_MODEL` | No default model names; provider needs key + model |
| Groq controls | `GROQ_MAX_COMPLETION_TOKENS` (768), `GROQ_REASONING_EFFORT` (low), `GROQ_REASONING_FORMAT` (hidden), `LLM_REQUEST_TIMEOUT_SECONDS` (60) | Caps free-tier token use; hides reasoning; retries without reasoning if empty |
| Reranker | `RERANK_PROVIDER` (`auto`), `RERANK_CANDIDATES` (160), `RERANK_MODEL` (local cross-encoder), `COHERE_API_KEY`, `COHERE_RERANK_MODEL` (`rerank-v3.5`) | Cohere cloud-first if key; local fallback |
| Confidence | `RAG_CONFIDENCE_MODE` (`heuristic`/`ragas`/`off`), `RAG_CONFIDENCE_ASYNC` (true), `RAG_CONFIDENCE_JOB_TTL_SECONDS` (900), `RAG_CONFIDENCE_TIMEOUT_SECONDS` (90), `RAG_CONFIDENCE_MAX_WORKERS` (2), `RAG_CONFIDENCE_MAX_JOBS` (32) | Heuristic default avoids judge cost; async ragas is bounded per process |
| Privacy/logging | `RAG_LOG_CONTENT` (false), `ACCESS_LOG_ENABLED` (true), `ACCESS_LOG_PATH` (`logs/access.jsonl`) | Raw question/answer opt-in; access log never stores body text |
| Security/quota | `APP_API_KEY`, `REQUIRE_API_KEY`, `TRUST_PROXY_HEADERS`, `ENABLE_TEST_UI`, `CORS_ORIGINS`, `RATE_LIMIT_ENABLED`, `RATE_LIMIT_QUERIES` (5), `RATE_LIMIT_WINDOW_SECONDS` (86400) | Demo identity: shared API key + per-IP quota; test UI toggle |
| Persistent limiter | `UPSTASH_REDIS_REST_URL`, `UPSTASH_REDIS_REST_TOKEN` | Optional; otherwise in-memory per process |
| Other | `HF_TOKEN` | Optional Hugging Face access/deploy |

Optional dependency groups in `pyproject.toml`:

- Base: open-clip-torch, pandas, pillow, pyarrow, qdrant-client, **scikit-learn==1.8.0**, sentence-transformers, cohere, torch, tqdm, transformers.
- `demo`: fastapi, uvicorn, python-multipart, google-genai, groq, python-dotenv.
- `ragas`: ragas, langchain-groq, langchain-google-genai, google-genai, groq, python-dotenv.
- `dev`: pytest.
- Ruff config: line length 100, target py311, rules E4/E7/E9/F/I/B/UP/S/RUF with documented ignores.

---

## 7. Evaluation methodology and results

### 7.1 Frozen retrieval protocol

- **Corpus:** 3,851 image-backed IU X-Ray studies; 104 image-less studies excluded.
- **Labels:** 17 tracked labels; relevance for a query is sharing the query study's positive label.
- **Metrics:** macro P@10 and macro MAP (and hit@10 / recall@10 in CSVs), macro over 17 labels; rarest-8 P@10 over the eight least prevalent labels (`edema_congestion`, `interstitial_opacity`, `nodule_mass`, `other_abnormal`, `pleural_effusion_or_blunting`, `vascular_calcification`, `scarring_fibrosis`, `tortuous_aorta`).
- **CIs:** 95% bootstrap CIs, 1,000 resamples over query studies, seed 42.
- **Folds:** study-grouped 5-fold split; evaluation leaves the query fold out for index/model fitting. Not patient-grouped—if one patient contributes multiple studies, those could cross folds.
- **Chance:** per-label prevalence `(n_queries - 1) / (N - 1)` roughly, macro average over labels (9.52% P@10; rarest-8 4.93%).

### 7.2 Headline results

| System | Macro MAP | Macro P@10 | Rarest-8 P@10 | Source |
|---|---:|---:|---:|---|
| Raw BiomedCLIP image | 0.1044 | 0.1229 | 0.0575 | `results/baselines.csv` |
| Mean-centered image | 0.1289 | 0.1849 | 0.1123 | `results/diagnostics.csv` / `projection.csv` |
| Text (indication), centered, `has_indication` subset (2,112 queries) | 0.1153 | 0.1220 | — | `results/fusion.csv` |
| Fusion (image + indication), `has_indication` | 0.1321 | 0.1900 | — | `results/fusion.csv` |
| Whitened image (top 3 PCs removed) | 0.1107 | 0.1583 | — | `results/projection.csv` |
| **Supervised 17-d projection (`proj-v1`)** | **0.1594** | **0.2160** | **0.1430** | `results/projection.csv` |
| ORACLE (leaky; all 3,851) | 0.1512 | 0.2599 | 0.1680 | `results/fusion.csv` |

Supporting findings:

- Centering lifted macro P@10 from **12.29% → 18.49%** and rarest-8 from **5.75% → 11.23%**. Raw BiomedCLIP embeddings appear anisotropic; raw cosine acts like "typicality" ranking.
- Projection improved macro MAP over centered by **+0.03052** (95% CI +0.02839 to +0.03248) and rarest-8 P@10 by **+0.03071** (CI +0.02215 to +0.03890).
- Gain is precision, not recall: hit@10 moved only **70.00% → 70.38%**.
- View matching on top of centering **lowered** MAP (0.1289 → 0.1204), so it is not used.
- Linear probe on centered embeddings: macro ROC-AUC **0.768**, rarest-8 AUC **0.751**.
- `nodule_mass` supervised P@10 remains **5.87%** (CI 4.73–7.12) vs chance 4.75%; `other_abnormal` **5.71%** vs chance 4.94%.
- Per-label MAP examples: supervised projection raises `pleural_effusion_or_blunting` from 0.1412 → 0.2008 and `tortuous_aorta` from 0.0667 → 0.0792; `normal` is 0.5265 MAP / 54.63% P@10 under projection.

### 7.3 Negative text/fusion result

- Indication fusion vs centered image on all 3,851 queries: macro MAP **+0.00056** (95% CI +0.00012 to +0.00098); rarest-8 P@10 **−0.00076** (CI −0.00401 to +0.00242).
- On the 2,046 queries having an indication and a relevant candidate: macro MAP **+0.00095** (CI +0.00024 to +0.00169); rarest-8 P@10 **−0.00145** (CI −0.00728 to +0.00441).
- Indication-only text retrieval: **12.20%** macro P@10 on 2,112 queries vs centered image **18.92%** on the 2,046-query indication subset.
- Fusion sensitivity is flat for alpha ∈ [0.1, 0.3]; the tuned alpha is not a sharp optimum.
- The oracle uses the study's own report embedding against report-derived labels; it is leaky by construction and is a ceiling, not a target.

### 7.4 Robustness checks (`results/failure_analysis.csv`)

These are not directly comparable to the main table because each changes candidates or relevance:

| Check | System | Macro P@10 | Rarest-8 P@10 |
|---|---|---:|---:|
| Remove `normal` studies from candidate pool | Mean-centered | 21.75% | 14.28% |
| Remove `normal` studies from candidate pool | Supervised projection | **24.18%** | **16.75%** |
| MeSH-derived positives only (15 labels) | Mean-centered | 16.58% | 11.37% |
| MeSH-derived positives only (15 labels) | Supervised projection | **19.23%** | **14.39%** |

Ordering is preserved in both checks. The failure analysis file has 374 rows, including top-10 failure composition, normal-removal, MeSH-only, and 20 sampled rare-label failures.

### 7.5 Grounded QA evaluation (`results/rag_eval.csv`)

40 answerable study-mode questions from fold 0, 15 text-only questions, 10 unanswerable/unsafe questions; seed 42. Committed run uses deterministic extractive fallback (no provider keys at run time); same generation/verifier paths.

| Group / metric | n | Value |
|---|---:|---:|
| answerable — citation validity | 40 | 1.000 |
| answerable — numeric-claim accuracy | 40 | 1.000 |
| answerable — unsupported-sentence rate | 40 | 0.000 |
| text-only — citation validity | 10 | 1.000 |
| text-only — numeric-claim accuracy | 10 | 1.000 |
| text-only — answered / refused | 15 | 10 / 5 |
| text-only — image-card coverage | 120 | 1.000 |
| answerable + unanswerable — refusal precision | 50 | 1.000 |
| answerable + unanswerable — refusal recall | 50 | 1.000 |
| all — no-context ablation uncited claim rate | 65 | 1.000 |
| answerable — gold-stat mismatches | 40 | 0 |

### 7.6 Whole-system RAGAS evaluation (`results/ragas_eval.csv`)

10-question sample (6 study-mode, 4 text-only; 9 answered, 1 weak-retrieval refusal), generator/judge Gemini `gemini-3.1-flash-lite`:

| Layer | Metric | Value |
|---|---|---:|
| Retrieval against dataset labels | label precision | 0.7175 |
| Retrieval against dataset labels | hit@k | 1.000 |
| Retrieval against dataset labels | average precision | 0.8691 |
| Retrieval against dataset labels | label coverage | 0.7175 |
| Coverage | image-card coverage | 1.000 |
| Generation | faithfulness | 0.8784 |
| Generation | answer relevancy | 0.6901 |
| Generation | answer correctness | 0.7193 |
| Verification | citation validity | 1.000 |
| Verification | numeric claims / correct | 6.33 / 5.89 |
| Verification | dropped sentences per answer | 0.10 |

RAGAS scores are LLM judgements of grounding/agreement, not clinical correctness or ground truth.

### 7.7 Reranker tuning and single-query latency

- Reranker tuning check (6 held-out study queries; mean share of query gold label in top 10): 0.150 semantic-only (40 candidates) → 0.617 (40 reranked) → 0.767 (80) → 0.883 (160). This motivated `RERANK_CANDIDATES=160`.
- Single-query latency on Ryzen 5 PRO 5650U (`results/perf_single_query.json`; single sample):

| Configuration | Warm answer | Notes |
|---|---:|---|
| Production default (heuristic confidence, local rerank) | ~12.7–13 s | image arm ~2.6 s, image rerank ~2.5 s, text arm ~2.2 s, text rerank ~1.9 s, generation ~7.9 s |
| RAGAS + async (answer only) | ~12–35 s | confidence continues in background |
| RAGAS inline (old default) | ~51 s | generation ~8.5 s + RAGAS ~38 s |
| First query in a process (cold) | +~13 s (measured cold query ~54 s total) | cross-encoder load ~9 s, text tower ~5 s, corpus ~2.4 s |

Local cross-encoder reranking cost is significant (~3.9 s over ~304 docs); Cohere Rerank removes local CPU cost when a key is configured. The Cohere path is unit-tested for batching but has not been exercised with a live key in this environment.

---

## 8. Running and reproduction

### Environment

```bash
# Base pipeline/test environment
uv sync --dev

# API/UI
uv sync --extra demo

# Optional RAGAS
uv sync --extra ragas
```

**Note:** demo packages are in optional extras; a plain `uv sync` can remove them. Re-run the appropriate `--extra` before using API/RAGAS.

### Full pipeline

```bash
uv run python run_all.py
uv run python run_all.py --from run_fusion   # resume
uv run python run_all.py --only run_projection
uv run python run_all.py --force             # rerun selected steps
```

For the embedded store:

```powershell
$env:QDRANT_LOCAL_PATH = "data/qdrant_local"
uv run python run_all.py
```

### Search CLI / Python

```bash
uv run python -m src.search --image data/NLMCXR_png/CXR1_1_IM-0001-3001.png --k 10
```

```python
from src.search import search
results = search(["data/NLMCXR_png/CXR1_1_IM-0001-3001.png"], k=10, exclude_study_id=None)
```

Each result has `study_id`, `score`, `labels`, `fold`, `findings`, `impression`, `report`.

### API + UI

```powershell
uv sync --extra demo
$env:QDRANT_LOCAL_PATH = "data/qdrant_local"
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 7860
```

- Product UI: `http://127.0.0.1:7860/`
- Test-only diagnostics: `http://127.0.0.1:7860/test/` (404 if `ENABLE_TEST_UI=false`)
- OpenAPI docs: `http://127.0.0.1:7860/docs`
- Health probe: `GET /healthz`

### Frontend build / dev

```bash
cd frontend
npm install
npm run build        # tsc --noEmit && vite build → app/static/
npm run dev          # Vite dev server on port 5173 with /api proxy
```

### Optional checks and evaluations

```bash
# Hand label check (generate + score only after filling correct column)
uv run python -m src.data.build_hand_check
uv run python -m src.data.score_hand_check data/processed/hand_check.csv

# View classifier check (generate + score only after filling true_view)
uv run python -m src.eval.score_view_classifier
uv run python -m src.eval.score_view_classifier --score data/processed/view_check.csv

# RAG evaluations (out-of-band; not in run_all)
$env:QDRANT_LOCAL_PATH = "data/qdrant_local"
uv run python -m src.eval.rag_eval
uv sync --extra ragas
uv run python -m src.eval.ragas_eval --n 10 --provider gemini

# Tests
uv run pytest -q
uv run --with ruff ruff check .
node --test tests/proxy.test.mjs
```

Live E2E and local proxy verification:

```powershell
.venv\Scripts\python.exe scripts\e2e_live.py --base-url http://127.0.0.1:7860 --api-key <key> --expect-auth --stream
node scripts\proxy_local.mjs
.venv\Scripts\python.exe scripts\e2e_live.py --base-url http://127.0.0.1:8787 --via-proxy --stream
```

Cloud deployment steps (Vercel + FastAPI Cloud + Upstash/Qdrant) are documented in `Setup_Cloud_Guide.md`; no real cloud deployment was verified in this workspace.

---

## 9. Current status, limitations, and roadmap

### Done locally

- Report parsing, negation-aware labeler, study-level folds.
- BiomedCLIP image/text embeddings, view classifier, Qdrant collections.
- Frozen evaluation suite and results CSVs, failure analysis, indication check.
- Final `proj-v1` index and query bundle, `src.search` API/CLI.
- Grounded QA layer with retrieval arms, reranking, stats, context, Gemini/Groq, verification, refusal, confidence, SSE streaming, audit logs.
- FastAPI service, product UI with three modes and streaming Ask, test-only diagnostics, shared API key + per-IP quota, request-id tracing, CORS/security middleware.
- Vercel BFF proxy, local proxy harness, live E2E script, in-process E2E tests, proxy tests, CI workflow.
- README, status, cloud guide, data notes. (This documentation set adds `PROJECT_DOCUMENTATION.md`, `CASE_STUDY.md`, and `REPOSITORY_AUDIT_REPORT.md`.)

### Pending / not done

- 2–3 page writeup and figures in the original project plan.
- Live cloud deployment (Vercel + FastAPI Cloud) and public demo URL; no cloud credentials/access were available.
- Qdrant Cloud validation against a real cluster.
- Cross-dataset validation: MIMIC-CXR (credentialed access unavailable) and ROCOv2.
- Clinical governance gate: local validation, reader study, IRB/clinical governance/privacy approval, regulatory clearance; identity/roles/clinical audit layer beyond demo.
- Filled hand-check and view-check human samples; measured label precision/view accuracy.
- Contrastive projection head, view-aware indexing, or other stretch experiments.
- Multi-worker shared confidence-job store (current jobs are per-process).
- Repo commit/tracking finalization (working tree is dirty; frontend assets/deploy mismatch documented in the audit report).

### Key limitations

- **Proxy labels:** labels come from MeSH + text rules; precision is unmeasured; `normal`/`other_abnormal` are fallback buckets.
- **Narrow representation:** 17-d supervised projection optimizes agreement with the labeler and can discard clinically relevant visual similarity outside the 17 labels.
- **Low recall headroom:** hit@10 is ~70.4%; projection improves precision within top 10, not whether any relevant case is found.
- **Rare labels weak:** `nodule_mass` and `other_abnormal` near chance; rarest-8 remains noisy.
- **Text channel narrow:** 2,112/3,955 studies have usable indication; 1,843 do not; fusion gives no practical gain.
- **Fold grouping:** study-grouped, not patient-grouped; possible patient-level leakage across folds.
- **104 image-less studies excluded** from index and demo.
- **View classifier unvalidated:** no human accuracy number yet.
- **Single-institution data:** no external validation or reader study; no clinical/regulatory clearance.
- **RAG provenance:** committed `rag_eval.csv` is extractive fallback; `ragas_eval.csv` is a 10-question LLM-judged sample; RAGAS is directional, not a benchmark.
- **Text-only refusal overlap:** report-v1 similarity distributions overlap on/off topic; refusal is conservative floor + clinical anchor; 5/15 text-only eval questions refused.
- **Reranking changes image-arm semantics:** returned ten are question-aware reranked candidates, not pure image-space top 10.
- **Streaming:** no resume/cancel; UI falls back to `/api/ask` if stream drops.
- **Demo identity:** single shared key + IP quota; no accounts, roles, per-user quota, or clinical audit; async confidence jobs per process.

### Roadmap (from `PROJECT_STATUS.md`)

- **P0:** writeup/figures; live cloud deployment; public demo decision.
- **P1:** rarest-label robustness/second label source; view-aware indexing.
- **P2:** contrastive projection head; ROCOv2 cross-dataset retrieval; MIMIC-CXR once credentialed; clinical governance gate.

---

## 10. Documentation index

| Document | Purpose |
|---|---|
| `README.md` | Main overview, features, results, reproduction, routes, RAG details, limitations |
| `PROJECT_STATUS.md` | Detailed engineering status, inventory, results, limitations, roadmap, plan traceability |
| `DATA.md` | Dataset download/layout notes |
| `Setup_Cloud_Guide.md` | Vercel + FastAPI Cloud + Upstash/Qdrant deployment, security and governance gate |
| `xray_similar_case_retrieval_plan.md` | Original project plan, protocol, baselines, deliverables, stretch goals |
| `CASE_STUDY.md` (new) | Narrative case study: problem, experiments, results, negative findings, lessons |
| `REPOSITORY_AUDIT_REPORT.md` (new) | Read-only audit of unused/orphan/scratch files, images, plans, status, risks |
