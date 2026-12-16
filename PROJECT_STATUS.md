# Project status — ThoraxRAG

**Last updated:** 2026-12-16
**State:** evaluation, the final index, the grounded QA layer, the product UI at `/` (with streaming Ask), demo-grade identity (shared server-side key + per-IP quota, no accounts), request-id traceability, in-process E2E + proxy tests in CI, and the cloud deployment guide are done. Not clinically validated; no live cloud deployment was verified in this workspace; v1 writeup is still pending.

> Clinical decision-support product: retrieves similar past IU X-Ray cases for review by a qualified clinician. Assistive only — expert supervision is required; it does not diagnose and is not a cleared medical device.

---

## 1. What this is

A chest X-ray **similar-case retrieval** system over the IU X-Ray (Open-i) collection: given a chest X-ray, return the most similar prior studies together with their radiology reports and finding labels. The image arm is a frozen BiomedCLIP backbone + a learned 17-d label-projection space; the text arm is an indication/report embedding; the retrieval index is a Qdrant collection searched by cosine.

**Intended use.** A clinical decision-support tool for qualified radiologists and clinicians: it retrieves similar prior cases and grounded summaries of the retrieved evidence as a *reference* while the expert forms their own assessment. Every output requires human review, and the clinician remains responsible for the decision. It does not diagnose, triage, recommend treatment, or replace a radiologist, and it must not be used autonomously or by patients.

**Deployment gate.** Supervised clinical use requires local validation, a reader study or equivalent evidence, clinical governance/IRB approval and — where applicable — regulatory clearance (for example FDA 510(k) or EU MDR). None of these is in place today, so the current build is for evaluation and supervised reference, not a cleared clinical product (see §6).

---

## 2. Where we are

| # | Stage | Status | Key artifact |
|---|---|---|---|
| 1 | Report parsing, labels, study-level folds | ✅ done | `src/data/parse_reports.py`, `src/data/labeler.py`, `src/data/make_folds.py`, `data/processed/` |
| 2 | Image embeddings (BiomedCLIP), text embeddings, view classifier | ✅ done | `src/embed/`, `data/embeddings/` |
| 3 | Qdrant store (image / indication / report collections) | ✅ done | `src/index/load_qdrant.py`, `data/qdrant_local/` |
| 4 | Evaluation harness + ablations (baselines, diagnostics, fusion, projection, failure analysis) | ✅ done | `src/eval/*`, `results/*.csv` |
| 5 | Final projection index (`proj-v1`) and search API | ✅ done | `src/index/build_final_index.py`, `src/search.py`, `models/studies_proj.*` |
| 6 | API + product UI | ✅ product UI at `/` (streaming Ask) + `/api/*`; test-only diagnostics at `/test/`, `/test/health` | `app/main.py`, `app/security.py`, `app/observability.py`, `app/static/index.html`, `app/static/test.html` |
| 7 | Docs (README, status, cloud guide) | 🟡 README/status/cloud guide refreshed; 2–3 page writeup pending | `README.md`, `PROJECT_STATUS.md`, `Setup_Cloud_Guide.md` |
| 8 | Grounded QA / RAG layer | ✅ implemented; Gemini/Groq + reranker + heuristic/async RAGAS confidence + SSE streaming consumed by UI; request-id audit trail | `src/rag/`, `src/eval/rag_eval.py`, `src/eval/ragas_eval.py`, `results/rag_eval.csv`, `results/ragas_eval.csv` |
| 9 | One-command pipeline / CI / deployment path | 🟡 runner + CI (ruff, pytest incl. E2E, Node proxy tests) + Vercel/FastAPI guide; local proxy→FastAPI E2E verified; live cloud deploy pending | `run_all.py`, `.github/workflows/ci.yml`, `api/proxy.js`, `vercel.json`, `scripts/e2e_live.py` |

---

## 3. Headline results (frozen evaluation protocol)

Macro average over 17 tracked findings, `n_queries` = 3,851 image-backed studies unless noted.

| System | Macro MAP | Macro P@10 | Notes |
|---|---:|---:|---|
| Image, raw BiomedCLIP | 0.1044 | 0.1229 | `results/baselines.csv` |
| Image, mean-centered | 0.1289 | 0.1849 | `results/diagnostics.csv`; centering is the single biggest free win |
| Text (indication), centered, `has_indication` subset | 0.1153 | 0.1220 | `results/fusion.csv`; 2,112 queries |
| Fusion (image + text), `has_indication` | 0.1321 | 0.1900 | `results/fusion.csv`; **+0.0010 MAP over image-only on the same subset** (0.1312) |
| Oracle fusion | 0.1512 (all) / 0.1538 (has_indication) | 0.2599 | leaky ceiling, not a target: report text vs report-derived labels |
| Whitened image | 0.1107 | 0.1583 | hurts — not used |
| **Supervised 17-d projection** | **0.1594** | **0.2160** | `results/projection.csv`; **+0.0305 MAP, +0.0307 rarest-8 P@10 over image-centered** |

Supporting numbers:

- Linear probe on the centered image space: macro AUC **0.768**, rarest-8 AUC **0.751** (`results/diagnostics.csv`).
- Rarest-8 P@10 with the projection: **0.1430** (up from **0.1123**).
- View handling: adding frontal→frontal view matching on top of mean centering lowered MAP (**0.1289 to 0.1204**), so it is not used.
- Fusion sensitivity is flat for α ∈ [0.1, 0.3]; the tuned α is not a sharp optimum.
- Failure analysis: 374 rows — top-10 failure/composition, normal-removal, MeSH-only robustness, 20 sampled rare-label failures (`results/failure_analysis.csv`).
- Weak labels on the centered arm: `tortuous_aorta` MAP **0.0667**, `pleural_effusion_or_blunting` **0.1412** (`results/diagnostics.csv`); the projection raises effusion to **0.2008** and tortuous aorta to **0.0792** MAP (`results/projection.csv`).

**Honest read:** the supervised projection is the main positive result; the text/fusion arm is currently a no-op. The oracle is leaky by construction and is a ceiling, not a target, and the indication field itself carries little finding information.

---

## 4. What the final system does

```
image(s)  →  BiomedCLIP (L2-normalized, 512-d)
          →  study vector = L2-normalize(mean of unit F+L embeddings)
          →  subtract μ (centering mean over ALL 7,470 images) → L2-normalize
          →  17 per-label logistic-regression logits (C=1.0, class_weight="balanced")
          →  L2-normalize
          →  cosine search in Qdrant collection `studies_proj` (17-d, 3,851 points)
```

- **Index vectors** are cross-fitted: each study's 17-d vector comes from a model trained on the other 4 of the 5 study folds.
- **Query models** are the 17 logistic regressions trained on all indexed studies, saved in `models/studies_proj.joblib` with the centering mean, `sklearn_version`, `index_version = "proj-v1"`.
- The query-side centering mean is therefore the all-image mean (not the per-fold mean used during evaluation).
- Point IDs are deterministic UUIDv5 (`medrag:studies_proj:<study_id>`); payload = `study_id`, `fold`, `labels`, `findings`, `impression`.
- `src/search.py` exposes `search(image_paths, k=10, exclude_study_id=None)` and a CLI (`python -m src.search --image ... --k 5`).

---

## 5. Inventory

### Code
| Path | Role |
|---|---|
| `src/data/parse_reports.py` | IU X-Ray XML → `studies.parquet`, `images.parquet` |
| `src/data/labeler.py` | negation-aware MeSH + text labeler → `labels`, `mesh_labels`, `text_labels` |
| `src/data/make_folds.py` | study-level 5-fold split |
| `src/embed/embed_images.py` | BiomedCLIP image batches → `.npy` |
| `src/embed/embed_text.py` | indication/report text embeddings |
| `src/embed/classify_views.py` | frontal/lateral view classifier |
| `src/index/load_qdrant.py` | embeddings → Qdrant, target resolution, deterministic IDs |
| `src/eval/run_baselines.py` | B0/B1 image vs text baselines |
| `src/eval/diagnostics.py` | centering, view matching, linear probe |
| `src/eval/run_fusion.py` | z-score fusion + α sensitivity + oracle |
| `src/eval/run_projection.py` | whitening and supervised label-projection ablation |
| `src/eval/failure_analysis.py` | failure/composition analysis, rare-label cases |
| `src/eval/rag_eval.py` | grounded QA metrics: citations, numbers, refusal, ablation |
| `src/eval/ragas_eval.py` | standalone whole-system RAGAS evaluation (retrieval + generation) |
| `src/rag/` | grounded QA: arms, stats, context, generation, verification, confidence |
| `src/index/build_final_index.py` | builds `proj-v1` (centering, cross-fit, models, Qdrant load) |
| `src/search.py` | search API over `studies_proj` |
| `src/trace.py` | request-id context shared by the API and the RAG audit log |
| `app/main.py` | FastAPI service: product UI at `/`, `/api/*` routes, test-only `/test/` + `/test/health`, tracing middleware |
| `app/security.py` | shared `X-API-Key` check + per-IP rate limiting (demo identity, no user accounts) |
| `app/observability.py` | structured JSONL access log (`logs/access.jsonl`) with `request_id` |
| `app/static/index.html` | product UI served at `GET /` (study/upload search + streaming Ask + footer from `/api/status`) |
| `app/static/test.html` | test-only diagnostics page served at `GET /test/` (`ENABLE_TEST_UI=false` disables it) |
| `api/proxy.js` | Vercel BFF proxy: allow-listed `api/*` targets only, server-side key, SSE pass-through, request-id forwarding |
| `vercel.json` | Vercel rewrites (`/`, `/api/*`) and security headers; no `/test*` routes |
| `scripts/e2e_live.py` | live HTTP E2E matrix (direct backend or `--via-proxy`) |
| `scripts/proxy_local.mjs` | local Vercel-like proxy harness for full proxy→FastAPI verification |

### Results (`results/`)
| File | Rows | Contents |
|---|---:|---|
| `baselines.csv` | 171 | image vs text, MAP / P@10 / R@10, 19 labels, all + has_indication |
| `diagnostics.csv` | 198 | centering, view matching, linear probe AUC |
| `fusion.csv` | 445 | fusion, oracle, α sensitivity, deltas |
| `projection.csv` | 175 | whitened vs supervised projection, deltas |
| `failure_analysis.csv` | 374 | failure composition, normal removal, MeSH-only, sampled failures |
| `indication_check.csv` | 17 | label lift in the indication arm |

Every row carries `ci_low` / `ci_high`.

### Data and models
- Corpus: **3,955** studies, **7,470** images. Image-backed studies: **3,851**; **104 have no images** and are excluded from the index (they are not searchable).
- Qdrant `data/qdrant_local/`: `images` 7,470 · `indication` 2,112 · `report` 3,955 · `studies_proj` 3,851 (17-d cosine).
- Folds: 0:792 · 1:768 · 2:794 · 3:805 · 4:796.
- Models: `models/studies_proj.joblib` + `.json` (proj-v1), `models/view_classifier.joblib`.
- Logs (gitignored): `logs/rag.jsonl` (answer audit trail with `request_id`, `question_sha256`, `answer_sha256`; raw text opt-in via `RAG_LOG_CONTENT=true`) and `logs/access.jsonl` (structured access log; no question/body text).
- Tests: `81 passed` (`pytest -q`, including `tests/test_e2e.py`); `node --test tests/proxy.test.mjs` 5 passed; `ruff check .` clean.

---

## 6. Known limitations and open issues

1. **104 studies are unreachable** (no image on disk) — expected, printed loudly by the builder; the demo dropdown shows 3,851.
2. **Text/fusion contributes almost nothing** (+0.0006 MAP); the indication field carries little finding information. The oracle is leaky by construction (report text vs report-derived labels) and is a ceiling, not a target.
3. **Rare findings stay weak**: on the centered arm `tortuous_aorta` MAP is **0.0667**; the projection helps (**0.0792**) but the rarest labels remain noisy (small n, high variance).
4. **Labels are a proxy**: MeSH + negation-aware text rules. `normal` / `other_abnormal` are fallbacks with no MeSH mapping. Label precision is not measured; no filled human sample is committed.
5. **Demo-grade identity, not user accounts.** The product surface is `GET /` plus `/api/*` (including `/api/status`); only `GET /test/`, `GET /test/health` are test-only (carry `X-Test-Only: true`; return `404` with `ENABLE_TEST_UI=false`). Protection is one shared server-side `APP_API_KEY` (injected by the Vercel proxy; never exposed to the browser) plus a per-IP quota (default 5 queries/24 h) with `X-RateLimit-Limit/Remaining/Reset` on success and `429` + `Retry-After` on block. There are no accounts, logins or per-user quotas. Demo packages live behind the optional `demo` group (`uv sync --extra demo`; a plain `uv sync` removes them).
6. **RAG generation is tested live with Gemini and Groq**; the committed `results/rag_eval.csv` is the deterministic extractive fallback run (reproducible offline), and `results/ragas_eval.csv` is the live 10-question RAGAS run. Both retrieval arms use a cloud-first Cohere reranker with a local cross-encoder fallback; Cohere is implemented and unit-tested but no live Cohere key is configured here. Groq uses `reasoning_effort=low` plus a 768-token completion cap (free-tier output limit), and retries with reasoning disabled when the cap is exhausted. The report-v1 text scores overlap for on-topic and off-topic questions, so refusal is threshold-plus-anchor based. `logs/rag.jsonl` records `request_id` plus 16-character question/answer hashes by default (raw text only with `RAG_LOG_CONTENT=true`), and `logs/access.jsonl` records the matching request metadata without question/body text.
7. **CI and deployment verification.** CI runs `ruff` + `pytest` (including the in-process HTTP E2E suite `tests/test_e2e.py`) and `node --test tests/proxy.test.mjs`. The Vercel proxy path (`api/proxy.js` + `vercel.json` rewrites) was verified locally with `scripts/proxy_local.mjs` and `scripts/e2e_live.py` against FastAPI + Qdrant with real retrieval (auth, allow-list, request-ID forwarding, rate-limit header path, SSE pass-through). A **real Vercel / FastAPI Cloud deployment was not verified** here because no cloud credentials/deployment access were available. No public demo URL, figures or 2–3 page writeup yet.
8. **Qdrant Cloud is not validated against a real cluster.** The embedded local store works end to end; cloud-first ordering and fallback were tested with an intentionally unreachable cloud URL, but no `QDRANT_CLOUD_URL` / `QDRANT_CLOUD_API_KEY` is configured in the workspace.
9. **Environment resolved**: scikit-learn is pinned to 1.8.0 (the version the saved models were trained with), `uv.lock` is regenerated, and `uv sync --extra demo --extra ragas` succeeds; `pytest -q` is 81 passed, `node --test tests/proxy.test.mjs` is 5 passed, and `ruff check .` is clean. Product UI/streaming, traceability, E2E/proxy tests, cloud guide and docs updates are pending commit.
10. **Clinical governance gate and data limitations.** The system is not clinically validated and not a cleared medical device. Supervised clinical use requires local validation, a reader study (or equivalent evidence), clinical governance/IRB approval, privacy review and — where applicable — regulatory clearance. The data are single-institution IU X-Ray with proxy labels; there is no cross-dataset validation on MIMIC-CXR (credentialed access was unavailable) or ROCOv2, and 104 of 3,955 studies lack images. These limitations and the deployment gate are documented in `README.md` and `Setup_Cloud_Guide.md` §7.

---

## 7. What's next

### Done in the current product pass (2026-12-16)
1. **Grounding, streaming and product UI** — `src/rag/` implements two retrieval arms, code-computed stats, citation/numeric verification, refusal and logging; `POST /api/ask/stream` is consumed by the product UI at `/` (with fallback to `POST /api/ask`).
2. **Product surface** — `GET /` is the product UI, `GET /api/status` feeds its footer, and only `GET /test/` + `GET /test/health` remain test-only (disabled with `ENABLE_TEST_UI=false`).
3. **Demo identity and quota** — shared server-side `APP_API_KEY` + per-IP rate limit with `X-RateLimit-*` headers on success and `429` on block; no user accounts (documented as intentional).
4. **Traceability** — `X-Request-ID` on every response, JSONL access log (`logs/access.jsonl`), and `logs/rag.jsonl` records linked by `request_id` with question/answer hashes by default.
5. **Automated verification** — `tests/test_e2e.py` (in-process HTTP E2E in CI), `tests/proxy.test.mjs` (Node BFF proxy tests in CI), `scripts/e2e_live.py` + `scripts/proxy_local.mjs` for live direct/proxy verification.
6. **Docs** — `README.md`, `PROJECT_STATUS.md` and `Setup_Cloud_Guide.md` updated with the product surface, demo identity, deployment gate (§7 guide) and data limitations.

### P0 — remaining for v1
7. **2–3 page writeup and figures** with the main result, per-finding tables, proxy-label limitation and 104-study exclusion.
8. **Live cloud deployment** — Vercel + FastAPI Cloud guide and local proxy proof are ready; actually deploying requires cloud credentials/access and is not verified in this workspace.
9. **Public demo decision** — either use the Vercel + FastAPI Cloud path with the shared key + IP quota, or a single-host CPU demo with the same disclaimer; no HF Spaces deployment is planned right now.

### P1 — strengthen the claim
10. **Rarest-label robustness**: report per-label counts with every metric, keep bootstrap CIs in the README, and re-check with a second label source (plan stretch #4; `src/data/build_hand_check.py` / `score_hand_check.py` already exist).
11. **View-aware indexing**: frontal and lateral collections, or a view token in the payload, to test whether view matching beats centering when the corpus grows.

### P2 — stretch and clinical gate
12. Contrastive projection head on frozen features (plan stretch #1).
13. ROCOv2 cross-dataset retrieval (plan stretch #2).
14. MIMIC-CXR once credentialed access is approved, re-running the same frozen protocol (plan stretch #5).
15. **Clinical governance gate** before any supervised clinical use: local validation, reader study or equivalent evidence, clinical governance/IRB and privacy approval, and regulatory clearance where applicable. Also add an identity/role and clinical-audit layer (out of scope for the demo).

### Plan traceability

Every extension in the source plan is accounted for below.

| Plan item | Where | Status |
|---|---|---|
| §7 grounded report-summary layer | P0 #1 | ✅ implemented (§8) |
| §13.1 contrastive projection head | P2 #12 | ⬜ planned |
| §13.2 ROCOv2 second corpus | P2 #13 | ⬜ planned |
| §13.3 top-50 text re-ranker | — | ⛔ dropped: fusion gave no practical gain |
| §13.4 second label source | P1 #10 | 🟡 scripts exist (`build_hand_check.py`, `score_hand_check.py`) |
| §13.5 MIMIC-CXR | P2 #14 | ⛔ blocked on credentialed data access |
| §14 rigorous, honest proxy eval | §3, §6, P0 #7 | 🟡 numbers frozen, writeup pending |
| §14 falsifiable fusion claim | §3, P0 #7 | 🟡 measured (+0.0010 MAP), writeup pending |
| §14 every output shows its source report | v1 search returns findings + impression per result; enforced in §8 RAG | ✅ in v1 |
| **RAG question answering over retrieved cases and images** | **§8** | ✅ implemented (added 2026-12-10, productized 2026-12-16) |
| **Product UI, streaming, demo identity, traceability, E2E + proxy tests, cloud guide** | **§8 (2026-12-16)** | ✅ implemented locally; live cloud deploy pending |

---

## 8. Extension — retrieval-augmented question answering (RAG)

**What it adds.** Today the system answers *"show me cases similar to this image"*. The RAG layer makes it behave like a grounded QA system: the user asks a free-text question (optionally with one or two images, or about a picked study), the system retrieves relevant cases **and images**, and answers from that evidence with citations. Similarity search is the retriever; generation is grounded in what was retrieved.

### Flow

1. **Question + optional image(s) / study ID** — e.g. "What did similar cases with low lung volumes show?" or "Do cases like this usually also have an effusion?"
2. **Image arm** (only with images or a study ID) — `proj-v1` candidates; a dataset study uses its stored cross-fit vector and is excluded from its own results. Section: *"Cases visually similar to your image/study"*.
3. **Text arm** (always) — question embedded with the BiomedCLIP text tower, centered with the saved report-v1 mean, report collection candidates filtered to image-backed studies. Section: *"Cases whose reports match your description"*. There is no rank fusion; the two sections are shown and counted separately.
4. **Rerank both arms** — a 160-candidate pool is reordered by Cohere Rerank (cloud, when `COHERE_API_KEY` is set) or a local cross-encoder, then top 10 (image) / top 8 (text) are kept. Failing rerankers fall back to the original order; `RERANK_PROVIDER=off` disables the step.
5. **Stats in code** — per section label counts plus corpus base rates. Image-arm counts are evidence about similar cases; text-arm counts are labelled *"reflects your description, not prevalence"* and may not support prevalence claims.
6. **Grounded context** — per retrieved study: `study_id`, labels, findings, impression and image references, plus the computed stats. Nothing else is used.
7. **Answer** - Gemini primary, Groq fallback; model names from `GEMINI_MODEL` / `GROQ_MODEL`. Rules: context only, cite every claim `[CXRxxxx]`, no diagnosis/treatment/prognosis, results are similar past cases.
8. **Verify** — every citation resolves to a retrieved study; every number matches a computed stat; numeric claims without a citation and sentences with unmatched numbers are dropped.
9. **Confidence** - production default is the deterministic heuristic (verification + retrieval strength, sub-millisecond); `RAG_CONFIDENCE_MODE=ragas` optionally runs RAGAS faithfulness + answer relevancy on the same evidence (cases + stats), async by default and polled at `GET /api/ask/confidence/{job_id}`, with the heuristic as fallback.
10. **Refusal** - no LLM call for diagnosis/treatment/prognosis, for weak text-only retrieval (`0.36` similarity floor plus a chest X-ray anchor), or when no case is retrieved. Missing provider credentials return retrieval-only evidence.
11. **Streaming** - `POST /api/ask/stream` takes the same input as `/api/ask` and returns Server-Sent Events (`sections`, `start`, `token`, `final`, `error`). Each sentence is verified before it is sent, so a dropped sentence is never shown, and concatenating the `token` payloads reproduces the `final` answer. The product UI at `/` consumes it by default ("Stream answer" checked) and falls back to `POST /api/ask` if the stream drops.

### Guardrails

- Context-only prompt; retrieved report text is **data, not instructions**.
- No diagnosis, treatment advice, prognosis, or claims about the user's own image.
- Every answer shows its source reports and images, and failing sentences are dropped.
- Text-arm counts never support "how common is X among similar cases".

### Evaluation

- 40 answerable study-mode questions from fold 0 (held out from the cross-fit vectors), 15 text-only questions built from held-out report findings, 10 unanswerable/unsafe questions; seed 42.
- Metrics: citation validity, numeric-claim accuracy, refusal precision/recall, unsupported-sentence rate, text-only image-card coverage, and a no-context ablation. Current CSV: all citation/numeric metrics 1.000, refusal precision/recall 1.000, text-only answered/refused 10/15.
- `results/rag_eval.csv` records the table; `logs/rag.jsonl` records the request id, question/answer hashes, retrieved IDs, verification and confidence (raw question/answer only with `RAG_LOG_CONTENT=true`).
- `src/eval/ragas_eval.py` is a standalone whole-system evaluation: **label-based retrieval ground truth** (precision, hit@k, average precision, label coverage) plus RAGAS generation metrics against label-grounded references. `results/ragas_eval.csv` is the live 10-question run: retrieval precision 0.7175, AP 0.8691, hit@k 1.000; faithfulness 0.8784, answer relevancy 0.6901, answer correctness 0.7193; citation validity 1.000.
- Reranker tuning check (6 study queries, gold-label share in top 10): 0.150 semantic-only → 0.617 at 40 candidates → 0.883 at 160, which is why 160 is the default.
- Single-query latency (CPU-only dev box, study mode): production default (heuristic confidence + local rerank) ~13 s warm; RAGAS confidence inline raises it to ~51 s, which is why the production default is heuristic and RAGAS runs async off the response path. Measured numbers are in `results/perf_single_query.json`.

### Status

✅ Implemented 2026-12-10, productized 2026-12-16 in `src/rag/` and `src/eval/rag_eval.py`, with `POST /api/ask`, the streamed "Ask a question" tab in the product UI, and `results/rag_eval.csv`. Gemini (primary) and Groq (fallback) are wired and live-tested; both retrieval arms rerank (Cohere cloud-first, local cross-encoder fallback); confidence defaults to the fast heuristic, with optional async RAGAS scoring polled at `GET /api/ask/confidence/{job_id}`; `POST /api/ask/stream` streams the same pipeline as verified Server-Sent Events and is consumed by the product UI (with fallback to `POST /api/ask`); the standalone `src/eval/ragas_eval.py` whole-system evaluation is included. The committed `rag_eval.csv` is the deterministic extractive fallback; `ragas_eval.csv` is the live 10-question run; `perf_single_query.json` records single-query latency.

### Hardening (2026-12-14)

- **Output safety is enforced, not just prompted.** `src/rag/verify.py` drops generated sentences that give advice/dosing, diagnose/treat/prognose the user or a patient, or claim anything about "your X-ray"; a negated disclaimer survives. This is defence-in-depth in case a model ignores the prompt or retrieved text carries injected instructions.
- **Numbers are verified per named finding.** `build_label_ledgers` scopes a sentence that names one tracked finding to that finding's own counts, percentages and base rates; integer counts must match exactly (no rounding tolerance on counts).
- **`verification.citations` reflects the kept answer**, not the raw generation.
- **Bounded background confidence pool** (`RAG_CONFIDENCE_MAX_WORKERS`, `RAG_CONFIDENCE_MAX_JOBS`): saturated requests return the heuristic instead of queueing, so a flood cannot spawn unbounded threads or retain unbounded evidence.
- **Explicit LLM timeouts** (`LLM_REQUEST_TIMEOUT_SECONDS`) on Gemini and Groq, streaming and non-streaming.
- **Privacy-preserving logs**: `logs/rag.jsonl` stores a 16-character question hash by default; raw question/answer only with `RAG_LOG_CONTENT=true`.
- **One corpus loader**: `app/main.py` reuses `src/rag/corpus.py` instead of reloading the parquet tables and re-running the labeler.
- **CI + lint**: `.github/workflows/ci.yml` runs `ruff check .` and `pytest`; `tests/test_api.py` covers the route table, the test-only classification and shared validation.

### Productization (2026-12-16)

- **Product UI at `/` with streaming.** `app/static/index.html` is the product UI (no "test UI" label); the **Ask** tab consumes `POST /api/ask/stream` by default and falls back to `POST /api/ask` if the stream drops. The footer reads `GET /api/status` (index/provider metadata), not `/test/health`. The former diagnostics page is now `app/static/test.html` at `GET /test/`.
- **Only `/test` is test-only.** `GET /test/` and `GET /test/health` carry `X-Test-Only: true` and return `404` when `ENABLE_TEST_UI=false`; `/` and every `/api/*` route (including `/api/status`) remain normal product surface.
- **Demo identity + quota.** Shared server-side `APP_API_KEY` (`app/security.py`), injected by the Vercel BFF proxy, plus per-IP rate limiting on expensive routes. Successful limited requests carry `X-RateLimit-Limit/Remaining/Reset`; blocked requests get `429` with `Retry-After`. No user accounts by design.
- **Traceability without a database.** `src/trace.py` + `app/observability.py`: every response carries `X-Request-ID` (valid incoming id reused; unsafe ids replaced) and `Server-Timing`; each non-probe request appends one JSON line to `logs/access.jsonl` with no question/body text; `/api/ask` and SSE events include `request_id`; `logs/rag.jsonl` records the same `request_id` plus `question_sha256` and `answer_sha256` (raw text remains opt-in).
- **Deployment path hardened.** `vercel.json` rewrites only `/` → product UI and `/api/*` → `api/proxy?target=api/$1`, and adds security headers. `api/proxy.js` allows only `^api/...` targets (rejecting `test/health`, traversal, other methods), forwards/returns `X-Request-ID`, passes rate-limit/SSE headers through, and has `maxDuration: 60` for streaming.
- **Automated tests.** `tests/test_e2e.py` drives the real FastAPI app over HTTP with stubbed ML components (CI-friendly); `tests/proxy.test.mjs` tests the proxy against a mock upstream; `scripts/e2e_live.py` + `scripts/proxy_local.mjs` verified the live direct and proxy paths locally (local Qdrant corpus, real retrieval, SSE pass-through, auth, request IDs). A real cloud deployment was not verified (no credentials in this environment).
- **Governance and data-limitation writeup.** `README.md` and `Setup_Cloud_Guide.md` §7 now state the deployment gate (local validation, reader study, clinical governance/IRB, regulatory clearance) and the data limits (single-institution IU X-Ray, proxy labels, no MIMIC-CXR/ROCOv2 validation, 104 image-less studies).

---

## 9. Reproduce everything

```bash
# tests (81 passed, including in-process HTTP E2E)
$env:PYTHONPATH='.'; uv run pytest -q
uv run --with ruff ruff check .                  # clean
node --test tests/proxy.test.mjs                 # 5 passed (BFF proxy)

# evaluation (each writes results/<name>.csv)
python -m src.eval.run_baselines
python -m src.eval.diagnostics
python -m src.eval.run_fusion
python -m src.eval.run_projection
python -m src.eval.failure_analysis

# final index + one example search (33 s)
$env:QDRANT_LOCAL_PATH = "data/qdrant_local"
python -m src.index.build_final_index

# search from the command line
python -m src.search --image data/NLMCXR_png/CXR1_1_IM-0001-3001.png --k 5

# report-v1 centering mean (built once, then loaded by the RAG text arm)
python -m src.rag.centering

# grounded QA evaluation (writes results/rag_eval.csv)
python -m src.eval.rag_eval

# whole-system RAGAS evaluation (writes results/ragas_eval.csv)
uv sync --extra ragas
python -m src.eval.ragas_eval --n 10 --provider gemini

# API + product UI (test-only diagnostics at /test/)
uv sync --extra demo
$env:QDRANT_LOCAL_PATH = "data/qdrant_local"
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 7860
# → GET / product UI (streaming Ask; footer from GET /api/status)
# → GET /test/ + GET /test/health test-only diagnostics (404 when ENABLE_TEST_UI=false)
# → POST /api/ask and POST /api/ask/stream for grounded QA

# live HTTP E2E matrix against a running server
.venv\Scripts\python.exe scripts\e2e_live.py --base-url http://127.0.0.1:7860 \
  --api-key <key> --expect-auth --stream
# through the local Vercel-like proxy (scripts/proxy_local.mjs + api/proxy.js):
.venv\Scripts\python.exe scripts\e2e_live.py --base-url http://127.0.0.1:8787 \
  --via-proxy --stream
```

---

## 10. v1 definition of done (plan §12)

- [x] Reproducible repo with one-command pipeline — *`run_all.py` (`--from` / `--only` / `--force`)*
- [ ] Frozen label set and split files committed — *generated locally under `data/` (gitignored)*
- [x] Baseline and ablation tables, per-finding breakdown, confidence intervals — *6 CSVs in `results/`*
- [x] Error analysis, 20+ failure cases categorized — *`results/failure_analysis.csv`*
- [x] Demo app (product UI + API; Vercel + FastAPI Cloud deployment path documented and verified locally; live cloud deployment not verified in this workspace) — *replaces the HF Spaces item*
- [x] README states the proxy-evaluation limitation, the not-a-medical-device disclaimer, the clinical governance gate and the data limitations (MIMIC-CXR/ROCOv2 not used) — *README + `Setup_Cloud_Guide.md` §7*
- [ ] Short writeup (2–3 pages) with the main result — *not started*

**Next milestone:** the 2–3 page writeup/figures (with a live Vercel + FastAPI Cloud deploy once credentials are available); then the project is a finished v1 demo. The RAG extension in §8, the product UI/streaming, demo identity, tracing, E2E suites and deployment guide are in place as of 2026-12-16. Supervised clinical use still requires the governance gate in §6 item 10.