# Case Study — ThoraxRAG

## Similar-case retrieval for chest X-rays: what worked, what didn't, and what it took to make it defensible

**Project:** ThoraxRAG (repository folder `medRAG`)  
**Snapshot:** 2026-12-16  
**Domain:** chest radiograph retrieval and grounded question answering over IU X-Ray  
**Status:** working local prototype with frozen evaluation, API/UI, RAG guardrails, tests, and deployment path; not clinically validated, not a cleared medical device, no live cloud deployment verified.

---

## 1. The problem

Radiologists often reason by comparison: "Have I seen a case like this before, and what did the report say?" A useful decision-support tool should retrieve visually and clinically similar prior studies, show their original reports and labels, and answer questions about those retrieved cases **without pretending to diagnose the current patient**.

The project set out to answer two questions:

1. **Retrieval:** Can a pipeline over a public chest X-ray collection retrieve prior studies that share a query study's finding, across 17 tracked labels, using frozen folds and honest confidence intervals?
2. **Fusion and grounding:** Does adding indication text improve retrieval, especially for rare findings? Can a grounded QA layer summarize retrieved evidence with citations and safety checks rather than making ungrounded claims?

The project deliberately treated "does fusion help?" as a **falsifiable** question rather than a feature to assume.

### Why this is hard

- **Public labels are proxies.** IU X-Ray has radiology reports and MeSH tags, not a clean multi-label ground-truth diagnosis. The project builds labels from MeSH terms plus negation-aware text rules, with fallback `normal` and `other_abnormal` buckets.
- **The corpus is small and imbalanced.** 3,955 studies, 7,470 images, many rare findings; 104 studies have no image on disk.
- **The data are single-institution.** IU X-Ray is one collection from one acquisition era; no external validation was available in the workspace.
- **Resources.** No GPU, no credentialed MIMIC-CXR access, no cloud cluster configured.
- **Clinical safety is non-negotiable.** The system must not diagnose, recommend treatment, expose a false sense of certainty, or leak patient-like free text into logs.

---

## 2. Scope and constraints

| Constraint | Decision |
|---|---|
| Data | IU X-Ray (Open-i): 3,955 studies / 7,470 images; raw data gitignored, not redistributed |
| Compute | BiomedCLIP embeddings and local cross-encoder reranking |
| Evaluation | Frozen 5-fold study-grouped protocol; macro metrics over 17 labels; 1,000-resample bootstrap 95% CIs; seed 42 |
| Retrieval indexes | Qdrant collections: `images` (7,470), `indication` (2,112), `report` (3,955), `studies_proj` (3,851, 17-d) |
| Exclusions | 104 studies with no image cannot enter the image → logits index |
| Text channel | Indication field only (not full report) for fusion, because full report is the retrieval target |
| Product surface | FastAPI API + TypeScript React UI; three modes: dataset study, image upload, ask a question |
| Identity | Demo-grade: shared server-side API key + per-IP quota; no accounts |
| Deployment | Vercel static UI + BFF proxy + FastAPI Cloud + Upstash/Qdrant path documented; not live-tested |

---

## 3. Approach

### 3.1 Data and labeling

1. Parse 3,955 XML reports into cleaned studies and 7,470 image rows.
2. Build a 17-label taxonomy from MeSH mappings plus negation-aware text rules:
   - 15 tracked finding buckets;
   - `normal` and `other_abnormal` fallback buckets (no MeSH mapping).
3. Split studies into five greedy multilabel-stratified folds (792 / 768 / 794 / 805 / 796).
4. Embed images with BiomedCLIP in resumable CPU batches; embed indication and report text with the same BiomedCLIP text tower.
5. Classify frontal/lateral views with zero-shot scores plus a trained logistic head, with pair constraints for two-image studies.

**Known data boundary:** label precision was never measured. A 51-row stratified hand-check generator exists, but no filled sample is committed; the repository therefore makes no measured precision claim. Likewise, no human view-accuracy number is reported.

### 3.2 Retrieval experiments

The evaluation was intentionally staged so each idea could fail visibly:

| Stage | Question | Result |
|---|---|---|
| Raw BiomedCLIP image retrieval | How good is the backbone out of the box? | Macro P@10 **12.29%**, rarest-8 **5.75%**, macro MAP 0.1044 |
| Mean centering | Is the embedding space anisotropic? | Macro P@10 **18.49%**, rarest-8 **11.23%**, MAP 0.1289 — biggest free win |
| PCA whitening | Is decorrelation better than centering? | Macro P@10 15.83%, MAP 0.1107 — worse |
| View matching | Does frontal→frontal matching add value? | Map dropped 0.1289 → 0.1204 — not used |
| Indication text retrieval | Is indication text useful on its own? | Macro P@10 12.20% on 2,112 study subset |
| Image + indication fusion | Does text improve image retrieval? | +0.00056 macro MAP on all queries; rarest-8 P@10 −0.00076 — no practical gain |
| Oracle fusion | What is the ceiling if full-report text is used? | Macro P@10 25.99% / MAP 0.1512, but **leaky by construction**, not a target |
| Supervised 17-d projection (`proj-v1`) | Can a label-profile space beat raw image space? | Macro P@10 **21.60%**, rarest-8 **14.30%**, MAP **0.1594** — main positive result |
| Failure analysis | Are gains robust? | Normal-removal and MeSH-only checks preserve ordering; rare labels remain weak |

### 3.3 What the final retrieval system is

```text
image(s)
  → BiomedCLIP 512-d embeddings, L2-normalized
  → mean of unit image embeddings, renormalized
  → subtract all-image centering mean μ (512-d over 7,470 images)
  → L2-normalize
  → 17 per-label logistic-regression logits
       (C=1.0, class_weight="balanced", max_iter=2000, random_state=42)
  → L2-normalize 17-d logit vector
  → cosine search in Qdrant `studies_proj` (3,851 points, 17-d)
  → return top-k studies with original labels, findings, impression, report
```

- **Index vectors are cross-fitted:** each indexed study's 17-d vector comes from a model trained on the other four folds. This is what the frozen evaluation measures.
- **Query bundle:** 17 logistic models trained on all 3,851 indexed studies, saved with the all-image centering mean in `models/studies_proj.joblib`.
- **Self-exclusion:** dataset-study search excludes the query study's own point.
- **No query diagnosis:** uploaded images are embedded and searched only; labels shown belong to retrieved studies, not the query image. For a dataset study, its own dataset labels are shown for comparison and shared labels are highlighted.
- **In-sample nuance:** `POST /api/search/study` re-embeds the query and uses the all-data query bundle, so its query vector is in-sample and its scores are optimistic relative to frozen evaluation. The RAG image arm for a dataset `study_id` instead reads that study's stored cross-fit vector from Qdrant.

### 3.4 The RAG layer

The RAG layer turns retrieval into grounded QA over retrieved cases:

1. **Input:** free-text question plus optional dataset `study_id` and/or 1–2 uploaded images.
2. **Image arm (optional):** `proj-v1` candidates; dataset study uses stored cross-fit vector and excludes itself; uploads use `src.search.search`.
3. **Text arm (always):** question embedded with BiomedCLIP text tower, centered with saved `report-v1` mean, searched against the `report` collection restricted to image-backed studies.
4. **Rerank both arms:** candidate pool of 160 reordered by Cohere Rerank (cloud when `COHERE_API_KEY` is set) or a local cross-encoder; final top 10 image / top 8 text. Reranker failure preserves semantic order.
5. **Stats in code:** per-section label counts and corpus base rates. Text-arm stats are explicitly labelled *"reflects your description, not prevalence"* and cannot support prevalence claims about similar cases.
6. **Context:** only retrieved study IDs, labels, findings, impressions, image references, and computed stats. Report text is data, never instructions.
7. **Generation:** Gemini primary, Groq fallback; model names must come from env. If no provider is configured, return retrieval-only evidence.
8. **Verification:** every citation must resolve to a retrieved case; numeric claims must match code-computed stats for the named finding; integer counts must match exactly; numeric claims need citations; advice, dosing, diagnosis/treatment/prognosis, and patient attribution are dropped. If nothing survives verification, return a refusal.
9. **Refusal paths:** unsafe questions are refused before LLM calls; text-only retrieval below 0.36 similarity or without a chest X-ray clinical anchor is refused as weak; no cases → refusal/retrieval-only.
10. **Confidence:** default deterministic heuristic (verification + retrieval strength); optional RAGAS faithfulness + answer relevancy runs asynchronously on a bounded background pool, with heuristic fallback on timeout/error. `off` removes confidence.
11. **Streaming:** `POST /api/ask/stream` emits SSE events (`sections`, `start`, `token`, `final`, `error`). Every sentence is verified before emission; concatenated tokens reproduce the final answer.
12. **Logging:** `logs/rag.jsonl` stores request_id, 16-char hashes of question/answer by default, retrieved IDs, verification, confidence; raw question/answer only when `RAG_LOG_CONTENT=true`.

### 3.5 Productization and operations

- **API/UI:** FastAPI service serves the built React/TypeScript UI at `/`, real `/api/*` routes, and test-only diagnostics at `/test/`. The UI supports dataset study search, image upload search, and streaming Ask, with a permanent clinical decision-support banner and live footer metadata from `/api/status`.
- **Demo security:** shared `APP_API_KEY` known only to the Vercel BFF proxy, per-IP rate limit (default 5 queries / 24 h) using in-memory or Upstash Redis REST, `X-RateLimit-*` headers and `429` + `Retry-After`.
- **Traceability:** every response carries `X-Request-ID` and `Server-Timing`; non-probe requests append JSONL access records without query/body text; RAG logs share the request_id.
- **Deployment:** Vercel rewrites only `/`, `/assets/*`, `/api/*`; `api/proxy.js` allow-lists `api/*`, rejects traversal/test routes, injects the backend key server-side, and passes SSE and rate-limit headers.
- **Verification:** 81 pytest tests (including in-process HTTP E2E with stubbed ML), 5 Node proxy tests, frontend typecheck/build in CI, ruff in CI; local live E2E matrix exists.

---

## 4. Results

### 4.1 Retrieval headline

Frozen evaluation: 3,851 image-backed studies, 17 labels, macro averages, 95% bootstrap CIs (1,000 resamples, seed 42).

| System | Macro P@10 | Rarest-8 P@10 | Macro MAP |
|---|---:|---:|---:|
| Chance (label prevalence) | 9.52% | 4.93% | — |
| Raw BiomedCLIP | 12.29% [11.90, 12.70] | 5.75% [5.23, 6.28] | 0.1044 |
| Mean-centered | 18.49% [17.98, 19.00] | 11.23% [10.53, 11.97] | 0.1289 |
| **Centered + supervised projection (`proj-v1`)** | **21.60% [20.97, 22.23]** | **14.30% [13.36, 15.32]** | **0.1594** |
| Centered image + indication fusion | 18.55% [18.01, 19.12] | 11.15% [10.41, 11.97] | 0.1294 |
| ORACLE — leaky, not achievable | 25.99% [25.37, 26.62] | 16.80% [15.83, 17.76] | 0.1512 (all) |

What changed:

- **Centering was the single biggest free improvement.** Raw BiomedCLIP embeddings appear to share a common direction, so raw cosine ranking behaves like a "typicality" score. Subtracting the corpus mean and renormalizing lifted macro P@10 from 12.29% to 18.49% and rarest-8 from 5.75% to 11.23%. PCA whitening did **not** beat it (15.83% P@10), so the win is not simply decorrelation.
- **Supervised projection was the main positive result.** It raised macro P@10 by +3.11 percentage points over centering, rarest-8 by +3.07 points, and macro MAP by +0.03052 (95% CI +0.02839 to +0.03248). The labels are linearly decodable from frozen image features (macro ROC-AUC 0.768), so a simple per-label logistic head suffices.
- **The gain is precision, not recall.** Hit@10 (at least one relevant result in top 10) moved only from 70.00% to 70.38%. The projection improves the composition of the top 10, not whether a relevant case appears at all.
- **The cost is deliberate narrowness.** A 17-d bottleneck keeps what the labeler tracks and discards visual similarity outside those labels.

### 4.2 The negative result: indication fusion does not help

The central falsifiable question was whether image + indication text beats image-only, especially on rare findings. The answer was **no, not in any practical sense**:

- All 3,851 queries: macro MAP change **+0.00056** (95% CI +0.00012 to +0.00098); rarest-8 P@10 change **−0.00076** (CI −0.00401 to +0.00242).
- Queries with usable indications and a relevant candidate (2,046): macro MAP **+0.00095** (CI +0.00024 to +0.00169); rarest-8 P@10 **−0.00145** (CI −0.00728 to +0.00441).
- Text-only indication retrieval reached **12.20%** macro P@10 on 2,112 queries, versus **18.92%** for centered image retrieval on the 2,046-query indication subset.
- Only 2,112 of 3,955 studies have a usable indication (at least three content words after boilerplate/punctuation stripping); 1,843 do not.

**Why the oracle is not a target:** the ORACLE row uses each study's own report embedding against labels derived from that same report, so it is retrieving partly on its own answer key. It is a leaky ceiling (25.99% macro P@10), not an achievable query-time result. At query time, the indication field carries little finding information.

**Takeaway:** It is worth reporting a statistically detectable but practically useless effect as a negative result. The useful levers were image-only: mean centering and supervised label-profile projection.

### 4.3 Robustness and failure analysis

| Check | Mean-centered P@10 (all / rarest-8) | Projection P@10 (all / rarest-8) |
|---|---:|---:|
| Main evaluation | 18.49% / 11.23% | 21.60% / 14.30% |
| Remove `normal` candidates | 21.75% / 14.28% | 24.18% / 16.75% |
| MeSH-derived positives only (15 labels) | 16.58% / 11.37% | 19.23% / 14.39% |

Each robustness check changes the candidate pool or relevance definition, so values are not directly comparable to the main table. In both checks the ordering is unchanged and the projection still leads. Removing `normal` candidates raises P@10 because it removes a large, easy distractor class.

Remaining weaknesses:

- `nodule_mass` supervised P@10 is **5.87%** (95% CI 4.73–7.12) against 4.75% prevalence chance.
- `other_abnormal` is **5.71%** (CI 4.66–6.65) against 4.94% chance.
- `tortuous_aorta` improves from 0.0667 to 0.0792 MAP but remains noisy.
- 20 sampled rare-label failure cases are included in `results/failure_analysis.csv` (374 rows total).

### 4.4 Grounded QA evaluation

**Deterministic extractive-fallback run (`results/rag_eval.csv`)** — 40 answerable study-mode questions from fold 0, 15 text-only questions, 10 unanswerable/unsafe; seed 42. The committed run was produced without provider keys; generation/verifier paths are the same.

| Dimension | Result |
|---|---|
| Answerable citation validity / numeric accuracy / unsupported rate | 1.000 / 1.000 / 0.000 |
| Text-only citation validity / numeric accuracy | 1.000 / 1.000 |
| Text-only answered / refused | 10 / 5 |
| Text-only image-card coverage | 1.000 |
| Refusal precision / recall | 1.000 / 1.000 |
| No-context ablation uncited claim rate | 1.000 (65 cases) |
| Answerable gold-stat mismatches | 0 |

The no-context ablation is the point: without retrieved context, the same generator makes a specific uncited claim every time; the grounded path cites every numeric claim and passes verification.

**Live RAGAS sample (`results/ragas_eval.csv`)** — 10 questions (6 study-mode, 4 text-only; 9 answered, 1 weak-retrieval refusal), judge/generator Gemini `gemini-3.1-flash-lite`:

| Layer | Metric | Value |
|---|---|---:|
| Retrieval vs dataset labels | label precision | 0.7175 |
| Retrieval vs dataset labels | hit@k | 1.000 |
| Retrieval vs dataset labels | average precision | 0.8691 |
| Retrieval vs dataset labels | label coverage | 0.7175 |
| Coverage | image-card coverage | 1.000 |
| Generation | faithfulness | 0.8784 |
| Generation | answer relevancy | 0.6901 |
| Generation | answer correctness | 0.7193 |
| Verification | citation validity | 1.000 |
| Verification | numeric claims / correct | 6.33 / 5.89 |
| Verification | dropped sentences per answer | 0.10 |

RAGAS is an LLM judgement of grounding/agreement with label-grounded references. It is directional, not clinical ground truth.

**Reranking and latency.** On six held-out study queries, the mean share of the query's gold label in the top 10 rose from 0.150 with semantic-only 40 candidates to 0.617 (40 reranked), 0.767 (80), and 0.883 (160), motivating `RERANK_CANDIDATES=160`. On the dev box (Ryzen 5 PRO 5650U, single sample), the production default (heuristic confidence + local rerank) took ~12.7 s warm (~4.8 s retrieval, ~7.9 s generation) and ~54 s cold; RAGAS inline took ~51 s, which is why the production default is heuristic and RAGAS runs asynchronously off the response path.

---

## 5. Engineering decisions that mattered

### 5.1 Grounding is enforced in code, not just prompted

Prompts are not a security boundary. The verifier independently checks:

- every citation resolves to a retrieved study;
- every number matches a code-computed statistic **scoped to the finding named in the sentence**;
- integer counts match exactly;
- numeric claims without citations are dropped;
- advice, dosing, diagnosis/treatment/prognosis, and patient-specific claims are dropped, unless a negation/disclaimer survives (e.g. "this is not your X-ray");
- the citations reported are those from the kept text, not the raw generation.

Streaming preserves the same invariant: each sentence is verified before a token is emitted, so a dropped sentence is never shown. This matters because a model can ignore a prompt or retrieved report text can contain injected instructions.

### 5.2 Refusal and uncertainty are explicit

- Unsafe questions refuse before retrieval/LLM.
- Text-only weak retrieval is conservative: 0.36 similarity floor plus chest X-ray clinical anchor; 5 of 15 text-only evaluation questions were refused as weak.
- No LLM configured → retrieval-only evidence plus stats, not a fabricated answer.
- Confidence defaults to a cheap deterministic heuristic; RAGAS is optional, async, bounded, and falls back to heuristic on timeout/error.
- The UI never labels similarity as probability and states that retrieved labels belong to retrieved cases, not the query image.

### 5.3 Demo security without pretending to be an identity system

The demo intentionally has no accounts. It uses:

- a shared server-side `APP_API_KEY` injected by the Vercel BFF proxy (never exposed to the browser);
- per-IP rate limiting (default 5 queries / 24 h) backed by in-memory storage or Upstash Redis REST;
- allow-listed API targets in `api/proxy.js`; `/test/*` and traversal are not proxied;
- request-id tracing across access logs and RAG logs;
- hashed question/answer logging by default, raw text opt-in.

This is documented as demo-grade, not a clinical audit/identity layer. A production clinical system would need accounts, roles, retention controls, and clinical audit.

### 5.4 Evaluation and CI are reproducible

- Frozen folds, fixed seed, committed CSVs, bootstrap CIs.
- `run_all.py` orchestrates the 13-step pipeline with skip/resume/force.
- CI runs ruff, pytest (including in-process E2E with stubbed heavy ML), frontend typecheck/build, and Node proxy tests.
- Local live E2E exercises the real FastAPI + Qdrant path directly and through the local Vercel-like proxy.

---

## 6. Limitations and governance

The project is candid about what it does **not** establish:

- **No clinical validation or regulatory clearance.** No reader study, no external validation, no IRB/governance approval. Not a cleared medical device. Supervised clinical use is gated on local validation, reader study/equivalent evidence, clinical governance/IRB and privacy approval, and regulatory clearance where applicable.
- **Proxy labels are unvalidated.** Labels are MeSH + text rules; label precision is unmeasured because the hand-check sample is unfilled. `normal` and `other_abnormal` are fallback buckets.
- **Single institution.** IU X-Ray only; no MIMIC-CXR (credentialed access unavailable) or ROCOv2 validation.
- **Study-grouped folds, not patient-grouped.** If a patient has multiple studies, those could appear in different folds and leak patient-level appearance.
- **104 image-less studies unreachable.** The index and demo dropdown cover 3,851 of 3,955 studies.
- **View classifier unvalidated** against a filled human checklist.
- **Projection is narrow and recall is limited.** 17-d label profile discards visual similarity outside the taxonomy; hit@10 is ~70.4%.
- **RAG is bounded by retrieval quality.** Neighbours share a finding only 21.6% of the time vs 9.5% chance, so answers describe similar past cases, never the user's case. Text-only counts are non-prevalent; text retrieval similarity overlaps on/off topic.
- **Committed RAG eval is extractive fallback.** Live Gemini/Groq generation was exercised, but `rag_eval.csv` is the offline deterministic run; `ragas_eval.csv` is a 10-question LLM-judged sample.
- **Cloud path unverified.** Qdrant Cloud and a real Vercel + FastAPI Cloud deployment were not exercised in this workspace; the Cohere reranker path is implemented/unit-tested but no live Cohere key was configured.

---

## 7. Lessons learned

1. **Measure the embedding geometry before building complexity.** Mean centering was a one-line change that lifted macro P@10 by +6.2 points—larger than many modeling ideas. Raw cosine similarity in an anisotropic embedding space was measuring typicality, not similarity.

2. **A simple supervised bottleneck can beat raw representations for a label-defined task.** The 17-d logistic projection improved precision by aligning retrieval with the label definition. The trade-off is equally important: it is deliberately narrow and does not solve general visual similarity or recall.

3. **Test the claim you want to make, and publish the negative result.** Indication fusion was statistically detectable but practically useless (+0.00056 macro MAP) and did not help rare findings. The leaky oracle made the gap look closable only if one forgot that the oracle used the answer key.

4. **Check the ceiling's validity before treating it as a target.** Report-text oracle used report-derived labels, so it was leakage by construction. Naming it clearly prevented misleading model-selection goals.

5. **Retrieval quality is the ceiling for grounded QA.** At 21.6% top-10 label sharing, a RAG layer cannot honestly answer "does this patient have X?" It can only summarize similar past cases with counts, citations, and refusal when evidence is weak.

6. **Guardrails must be executable.** Citation, numeric, and safety verification in code caught what prompt instructions alone could not guarantee; sentence-level verification made streaming safe.

7. **Separate the demo surface from the test surface.** Only `/test/` and `/test/health` carry `X-Test-Only`; `/` and `/api/*` are the product. That separation simplified deployment and tests.

8. **Security trade-offs should be explicit.** A shared server-side key + per-IP quota is reasonable for a demo and clearly not an identity system. The proxy boundary keeps the key out of the browser and blocks test/internal routes.

9. **Reproducibility includes repo mechanics.** The methodology was reproducible, but the current working tree shows how easily frontend build artifacts, media renders, and scratch folders can drift from `.gitignore`/deployment docs. The audit report (`REPOSITORY_AUDIT_REPORT.md`) records those issues; they are operational work, not scientific ones.

---

## 8. What comes next

1. **Finish the v1 writeup and figures** (2–3 pages) around the frozen evaluation, RAG layer, proxy-label limitation, and 104-study exclusion.
2. **Resolve repository/deployment hygiene** before publishing: frontend asset tracking or Vercel build step; ignore generated media frames and `node_modules`; clean or archive scratch workbench files.
3. **Deploy to Vercel + FastAPI Cloud** and validate Qdrant Cloud with real credentials; run the existing live E2E matrix against the deployment.
4. **Strengthen the evidence:** fill the hand-check and view-check checklists; report label precision and view accuracy; consider a second label source and cross-dataset check (ROCOv2, MIMIC-CXR when credentialed).
5. **Clinical governance gate:** local validation, reader study or equivalent, IRB/clinical governance/privacy approval, regulatory clearance where applicable, and an identity/role/clinical-audit layer before any supervised clinical use.

---

## 9. One-paragraph summary

ThoraxRAG shows that on IU X-Ray, a BiomedCLIP pipeline becomes genuinely useful for label-aligned similar-case retrieval after mean centering and a 17-d supervised label-profile projection: macro P@10 rises from 12.29% (raw) to 21.60% (projection) and rarest-8 P@10 from 5.75% to 14.30%, with 95% bootstrap CIs over 3,851 studies. The falsifiable text-fusion hypothesis fails: indication text adds +0.00056 macro MAP and does not help rare findings, while the leaky report oracle is a ceiling, not a target. A grounded QA layer on top computes counts in code, verifies citations and numbers per finding, enforces output safety, supports streaming and async confidence, and refuses weak/unsafe queries—because retrieval quality and proxy labels bound how far a clinical claim can honestly go. The project is a strong evaluation prototype and a case study in honest negative results, not a validated medical device.
