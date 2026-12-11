# Project status — ThoraxRAG

**Last updated:** 2026-12-10
**State:** evaluation and the final index are done; the demo is a test-only FastAPI app; v1 is not finished (no one-command pipeline, no writeup, no public demo).

> Research prototype. Retrieves similar past cases from IU X-Ray. It does not diagnose. Not a medical device.

---

## 1. What this is

A chest X-ray **similar-case retrieval** system over the IU X-Ray (Open-i) collection: given a chest X-ray, return the most similar prior studies together with their radiology reports and finding labels. The image arm is a frozen BiomedCLIP backbone + a learned 17-d label-projection space; the text arm is an indication/report embedding; the retrieval index is a Qdrant collection searched by cosine.

---

## 2. Where we are

| # | Stage | Status | Key artifact |
|---|---|---|---|
| 1 | Report parsing, labels, study-level folds | ✅ done | `src/data/parse_reports.py`, `src/data/labeler.py`, `src/data/make_folds.py`, `data/processed/` |
| 2 | Image embeddings (BiomedCLIP), text embeddings, view classifier | ✅ done | `src/embed/`, `data/embeddings/` |
| 3 | Qdrant store (image / indication / report collections) | ✅ done | `src/index/load_qdrant.py`, `data/qdrant_local/` |
| 4 | Evaluation harness + ablations (baselines, diagnostics, fusion, projection, failure analysis) | ✅ done | `src/eval/*`, `results/*.csv` |
| 5 | Final projection index (`proj-v1`) and search API | ✅ done | `src/index/build_final_index.py`, `src/search.py`, `models/studies_proj.*` |
| 6 | Demo UI | 🟡 test-only | `app/main.py`, `app/static/index.html` at `http://127.0.0.1:7860/test/` |
| 7 | Docs (README, this status doc) | 🟡 partial | `README.md` rewritten; 2–3 page writeup pending |
| 8 | Grounded QA / RAG layer | 🟡 implemented; Gemini/Groq + reranker + RAGAS confidence | `src/rag/`, `src/eval/rag_eval.py`, `src/eval/ragas_eval.py`, `results/rag_eval.csv`, `results/ragas_eval.csv` |
| 9 | One-command pipeline / CI / public demo | 🟡 runner done; CI and public demo pending | `run_all.py` |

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
| `app/main.py`, `app/static/index.html` | **test-only** FastAPI demo (delete when testing is over) |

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
- Tests: `44 passed` (`pytest -q`).

---

## 6. Known limitations and open issues

1. **104 studies are unreachable** (no image on disk) — expected, printed loudly by the builder; the demo dropdown shows 3,851.
2. **Text/fusion contributes almost nothing** (+0.0006 MAP); the indication field carries little finding information. The oracle is leaky by construction (report text vs report-derived labels) and is a ceiling, not a target.
3. **Rare findings stay weak**: on the centered arm `tortuous_aorta` MAP is **0.0667**; the projection helps (**0.0792**) but the rarest labels remain noisy (small n, high variance).
4. **Labels are a proxy**: MeSH + negation-aware text rules. `normal` / `other_abnormal` are fallbacks with no MeSH mapping. Label precision is not measured; no filled human sample is committed.
5. **Demo is test-only**: no auth, no rate limiting, local-only, demo packages live behind the optional `demo` group (`uv sync --extra demo`; a plain `uv sync` removes them). Not a product surface.
6. **RAG generation is tested live with Gemini and Groq**; the committed `results/rag_eval.csv` is the deterministic extractive fallback run (reproducible offline), and `results/ragas_eval.csv` is the live 10-question RAGAS run. Both retrieval arms use a cloud-first Cohere reranker with a local cross-encoder fallback; Cohere is implemented and unit-tested but no live Cohere key is configured here. Groq uses `reasoning_effort=low` plus a 768-token completion cap (free-tier output limit), and retries with reasoning disabled when the cap is exhausted. The report-v1 text scores overlap for on-topic and off-topic questions, so refusal is threshold-plus-anchor based.
7. **No CI, no public demo** (HF Spaces), no figures, no writeup.
8. **Qdrant Cloud is not validated against a real cluster.** The embedded local store works end to end; cloud-first ordering and fallback were tested with an intentionally unreachable cloud URL, but no `QDRANT_CLOUD_URL` / `QDRANT_CLOUD_API_KEY` is configured in the workspace.
9. **Environment resolved**: scikit-learn is pinned to 1.8.0 (the version the saved models were trained with), `uv.lock` is regenerated, and `uv sync --extra demo --extra ragas` succeeds; `pytest -q` is 44 passed. Reranker/RAGAS changes are pending commit.

---

## 7. What's next

### P0 — finish v1
1. **Grounded QA layer** (plan §7/§8): implemented in `src/rag/` with two retrieval arms, code-computed stats, citation/numeric verification, refusal and logging. Gemini is the primary LLM and Groq is the fallback; without either provider the API returns retrieval-only evidence. `results/rag_eval.csv` records the deterministic-fallback evaluation and the no-context ablation.
2. **One-command pipeline** (`make data` / `make embed` / `make eval` or a single runner script) and a CI job running `pytest`.
3. **README writeup**: per-finding tables, the proxy-evaluation limitation, the not-a-medical-device disclaimer, and the 104-study exclusion.
4. **Decide the demo's fate**: keep the test-only FastAPI app for manual checks, or build the real demo (plan day 6–7: Gradio/HF Spaces on CPU) on top of `src/search.py`.
5. **Environment cleanup**: complete `uv sync` (resolve scikit-learn 1.8.0 vs 1.9.1) and pin the demo deps in an optional dependency group so they survive `uv run`.

### P1 — strengthen the claim
6. **Rarest-label robustness**: report per-label counts with every metric, bootstrap CIs in the README, and re-check with a second label source (plan stretch #4, `src/data/build_hand_check.py` / `score_hand_check.py` already exist).
7. **View-aware indexing**: frontal and lateral collections, or a view token in the payload, to test whether view matching beats centering when the corpus grows.

### P2 — stretch (after v1 is solid)
8. Contrastive projection head on frozen features (plan stretch #1).
9. ROCOv2 cross-dataset retrieval (plan stretch #2).
10. MIMIC-CXR once access is approved, re-running the same frozen protocol (plan stretch #5).
11. Deploy to Hugging Face Spaces (CPU) with the disclaimer and a 30-second demo recording.

### Plan traceability

Every extension in the source plan is accounted for below.

| Plan item | Where | Status |
|---|---|---|
| §7 grounded report-summary layer | P0 #1 | ⬜ not started |
| §13.1 contrastive projection head | P2 #8 | ⬜ planned |
| §13.2 ROCOv2 second corpus | P2 #9 | ⬜ planned |
| §13.3 top-50 text re-ranker | — | ⛔ dropped: fusion gave no practical gain |
| §13.4 second label source | P1 #6 | 🟡 scripts exist (`build_hand_check.py`, `score_hand_check.py`) |
| §13.5 MIMIC-CXR | P2 #10 | ⛔ blocked on data access |
| §14 rigorous, honest proxy eval | §3, §6, P0 #3 | 🟡 numbers frozen, writeup pending |
| §14 falsifiable fusion claim | §3, P0 #3 | 🟡 measured (+0.0010 MAP), writeup pending |
| §14 every output shows its source report | v1 search already returns findings + impression per result; enforced in §8 RAG | ✅ in v1 |
| **RAG question answering over retrieved cases and images** | **§8** | ⬜ planned (added 2026-12-10, beyond the original plan) |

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
9. **Confidence** — RAGAS faithfulness + answer relevancy per answer over the same evidence (cases + stats), with a heuristic fallback, returned in `confidence`.
10. **Refusal** - no LLM call for diagnosis/treatment/prognosis, for weak text-only retrieval (`0.36` similarity floor plus a chest X-ray anchor), or when no case is retrieved. Missing provider credentials return retrieval-only evidence.

### Guardrails

- Context-only prompt; retrieved report text is **data, not instructions**.
- No diagnosis, treatment advice, prognosis, or claims about the user's own image.
- Every answer shows its source reports and images, and failing sentences are dropped.
- Text-arm counts never support "how common is X among similar cases".

### Evaluation

- 40 answerable study-mode questions from fold 0 (held out from the cross-fit vectors), 15 text-only questions built from held-out report findings, 10 unanswerable/unsafe questions; seed 42.
- Metrics: citation validity, numeric-claim accuracy, refusal precision/recall, unsupported-sentence rate, text-only image-card coverage, and a no-context ablation. Current CSV: all citation/numeric metrics 1.000, refusal precision/recall 1.000, text-only answered/refused 10/15.
- `results/rag_eval.csv` records the table; `logs/rag.jsonl` records each question, retrieved IDs, answer, verification and confidence.
- `src/eval/ragas_eval.py` is a standalone whole-system evaluation: **label-based retrieval ground truth** (precision, hit@k, average precision, label coverage) plus RAGAS generation metrics against label-grounded references. `results/ragas_eval.csv` is the live 10-question run: retrieval precision 0.7175, AP 0.8691, hit@k 1.000; faithfulness 0.8784, answer relevancy 0.6901, answer correctness 0.7193; citation validity 1.000.
- Reranker tuning check (6 study queries, gold-label share in top 10): 0.150 semantic-only → 0.617 at 40 candidates → 0.883 at 160, which is why 160 is the default.

### Status

🟡 Implemented 2026-12-10 in `src/rag/` and `src/eval/rag_eval.py`, with `POST /api/ask`, the "Ask a question" UI tab, and `results/rag_eval.csv`. Gemini (primary) and Groq (fallback) are wired and live-tested; both retrieval arms now rerank (Cohere cloud-first, local cross-encoder fallback); per-answer RAGAS confidence and the standalone `src/eval/ragas_eval.py` whole-system evaluation are added. The committed `rag_eval.csv` is the deterministic extractive fallback; `ragas_eval.csv` is the live 10-question run.

---

## 9. Reproduce everything

```bash
# tests
$env:PYTHONPATH='.'; uv run pytest -q            # 44 passed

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

# test-only demo
uv sync --extra demo
$env:QDRANT_LOCAL_PATH = "data/qdrant_local"
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 7860
# → http://127.0.0.1:7860/test/  (POST /api/ask for grounded QA)
```

---

## 10. v1 definition of done (plan §12)

- [ ] Reproducible repo with one-command pipeline — *commands documented, no runner yet*
- [ ] Frozen label set and split files committed — *generated locally under `data/` (gitignored)*
- [x] Baseline and ablation tables, per-finding breakdown, confidence intervals — *6 CSVs in `results/`*
- [x] Error analysis, 20+ failure cases categorized — *`results/failure_analysis.csv`*
- [ ] Demo app on Hugging Face Spaces (CPU) — *local test-only app exists instead*
- [ ] README states the proxy-evaluation limitation and the not-a-medical-device disclaimer — *disclaimer present, limitation writeup pending*
- [ ] Short writeup (2–3 pages) with the main result — *not started*

**Next milestone:** close P0 items 1–3, then the project is a finished v1 ready to write up and demo. The RAG extension in §8 is the first v1.1 milestone.