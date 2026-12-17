# Repository Audit Report — ThoraxRAG

**Date:** 2026-12-16  
**Repository:** `D:\Portfolio\medRAG` (project: ThoraxRAG)  
**Mode:** Read-only audit. No existing file was deleted, moved, or modified. The only new files are this report and the two companion documents (`PROJECT_DOCUMENTATION.md`, `CASE_STUDY.md`).

---

## 1. Scope and method

The audit covers:

- the full working tree (tracked, untracked, modified, deleted, ignored);
- all top-level and nested directories except inside `data/` and `thoraxrag-promo/export_frames/` where only counts and sizes were measured;
- cross-references between files (imports, build scripts, HTML asset references, run_all steps, docs);
- the "plans" documents and the current status claims;
- images, media, generated artifacts and scratch files;
- repository hygiene and privacy-sensitive local files.

Checks performed:

- `git status --short`, `git ls-files`, `git diff --stat`, `git check-ignore`;
- per-directory file counts and byte sizes;
- reference cross-checks (e.g. every `thoraxrag-promo/assets/*` name occurs in `index.html`; `configs/default.yaml` is never loaded by code);
- test/lint/build verification where safe and read-only: `pytest -q`, `node --test tests/proxy.test.mjs`, `npm run typecheck` in `frontend/`. The frontend production build was **not** run because it rewrites `app/static/`; `ruff` is **not installed** in the local venv (CI installs it separately).

---

## 2. Inventory summary

### 2.1 Tracked repository

**88 tracked files.** By top-level path:

| Path | Tracked files |
|---|---:|
| `src/` | 41 |
| `results/` | 9 |
| `tests/` | 8 |
| `app/` | 6 |
| `models/` | 5 |
| `.agents/` | 2 |
| `scripts/` | 2 |
| root files (`README.md`, `PROJECT_STATUS.md`, `DATA.md`, `Setup_Cloud_Guide.md`, `xray_similar_case_retrieval_plan.md`, `run_all.py`, `pyproject.toml`, `uv.lock`, `opencode.json`, `vercel.json`, `.env.example`, `.gitignore`) | 12 |
| `.github/workflows/ci.yml`, `api/proxy.js`, `configs/default.yaml` | 3 |

### 2.2 Working-tree state (uncommitted)

`git status` shows a dirty tree:

**Modified (8):**

- `.github/workflows/ci.yml`
- `.gitignore`
- `PROJECT_STATUS.md`
- `README.md`
- `Setup_Cloud_Guide.md`
- `app/main.py`
- `app/static/index.html`
- `vercel.json`

**Deleted (1):**

- `app/static/test.html` (84 lines removed; replaced by `app/static/test/index.html`)

**Untracked (4 directories):**

- `app/static/test/`
- `frontend/`
- `thoraxrag-promo/`
- `workbench-video/`

Diff: 9 files changed, 99 insertions, 1,058 deletions (the large deletion is the old single-file `app/static/index.html` replaced by the Vite build output).

### 2.3 Disk usage

| Path | Size | Files | Tracked? |
|---|---:|---:|---|
| `data/` | ~2.7 GB | 12,000+ | No (ignored) |
| `data/NLMCXR_png/` | 1,306.2 MB | 7,471 (7,470 PNG + `Thumbs.db`) | No |
| `data/NLMCXR_png.tgz` | 1,297.8 MB | 1 archive | No |
| `data/NLMCXR_reports/` | 19.8 MB | 3,955 XML | No |
| `data/NLMCXR_reports.tgz` | 1.1 MB | 1 archive | No |
| `data/embeddings/` | 26.7 MB | 475 | No |
| `data/qdrant_local/` | 71.1 MB | 6 entries | No |
| `data/processed/` | 1.4 MB | 7 | No |
| `.venv/` | ~1.1 GB | — | No (ignored) |
| `frontend/` total | ~166 MB | 8,800 node_modules + 31 source/config files | **No (untracked)** |
| `frontend/node_modules/` | 166.2 MB | 8,800 | No (ignored) |
| `app/static/assets/` | 0.9 MB | 6 bundles | **No (ignored, but referenced by tracked HTML)** |
| `thoraxrag-promo/` | **5,953.5 MB** | 2,127 | **No (untracked, not ignored)** |
| ├ `export_frames/` | 5,806.3 MB | 2,100 PNG | No (untracked, not ignored) |
| ├ `thoraxrag-promo-1080p60.mp4` | 145.9 MB | 1 | No (untracked, not ignored) |
| ├ `assets/` | 1.1 MB | 13 | No |
| └ `src/`, `scripts/`, `index.html` | ~0.2 MB | 13 | No |
| `workbench-video/` | 26.4 MB | 2,531 (incl. node_modules) | **No (untracked, not ignored)** |
| `.playwright-mcp/` | 0.1 MB | 14 scratch files | No (ignored) |

---

## 3. Unused, orphan and generated files

Severity: **HIGH** = affects deployment/repo integrity; **MED** = wasted space or misleading docs; **LOW** = scratch/cleanup.

| Item | Category | Finding | Evidence | Severity |
|---|---|---|---|---|
| `thoraxrag-promo/export_frames/` (2,100 PNG, 5.8 GB) | Generated media | Only needed to re-encode the MP4, which already exists. Regenerable from `thoraxrag-promo/index.html` via `workbench-video/scripts/export_thorax.mjs`. Not ignored by git. | Default `OUT` in `export_thorax.mjs` is `../thoraxrag-promo/export_frames`; MP4 present. | HIGH (repo size) |
| `thoraxrag-promo/thoraxrag-promo-1080p60.mp4` (145.9 MB) | Generated media | Final render; not referenced by code or docs. Should be published/hosted, not committed. Not ignored. | No references found. | HIGH (repo size) |
| `workbench-video/node_modules/` | Dependency cache | Puppeteer install; not ignored (`.gitignore` only ignores `frontend/node_modules/`). | `git check-ignore` returns nothing. | HIGH (accidental commit) |
| `workbench-video/frames/` | Incomplete output | Contains only `_init.png` (the first screenshot from `export-frames.mjs`). No rendered sequence. | `frames` dir listing. | LOW |
| `workbench-video/server.err`, `server.out` | Scratch logs | Local `http.server` request log and empty stdout. | Contents read. | LOW |
| `workbench-video/_check.ps1`, `_syntax_check.mjs` | Scratch | Ad-hoc PowerShell/JS syntax check; `_syntax_check.mjs` is 0 KB. | File sizes. | LOW |
| `workbench-video/index.html` | Orphan experiment | Standalone 1920×1080 product video page; not referenced by any doc, script or build. The actual promo export targets `thoraxrag-promo/index.html` instead. | Cross-reference search. | LOW/MED |
| `.playwright-mcp/` (14 files) | Scratch | Browser automation page dumps/console logs from 2026-12-16. Already gitignored. | `.gitignore` line 45. | LOW |
| `app/static/test.html` (deleted, tracked) | Stale tracked artifact | Deleted in the working tree but not committed; `app/main.py` now serves `app/static/test/index.html` instead. A clean clone still has the old file and lacks the new one. | `git status`, `TEST_PAGE_PATH` in `app/main.py`. | HIGH (consistency) |
| `app/static/test/index.html` | Untracked build output | Required at runtime by `GET /test/`; would be missing in a clean clone. | `TEST_PAGE_PATH = APP_DIR / "static" / "test" / "index.html"`. | HIGH |
| `app/static/assets/*` (6 bundles) | Ignored build output | `app/static/index.html` (tracked, modified) references hashed bundles that `.gitignore` excludes. A clean clone serves broken pages. | `git check-ignore` → `.gitignore:33`; HTML asset refs. | HIGH |
| `frontend/` source | Untracked source | The UI source is entirely untracked; only its ignored `node_modules` is excluded. Docs already describe it as the source of `app/static/`. | `git status`. | HIGH |
| `configs/default.yaml` | Dead/legacy config | No Python module loads it; the labeler has the taxonomy in code. It references `labels.parquet` and `splits.json`, which are not produced by the current pipeline. `DATA.md` and the original plan also mention those legacy artifacts. | Full-tree text search: `default.yaml` occurs only in the plan and git index; `labels.parquet` / `splits.json` occur in `DATA.md`, the plan, and the YAML. | MED |
| `data/processed/hand_check.csv` (51 rows) | Unfilled validation artifact | `correct` column is blank for all 51 rows, so no precision number can be computed. The tooling (`build_hand_check.py`, `score_hand_check.py`) exists. | Column value counts. | MED |
| `data/processed/view_check.csv` (100 rows) | Unfilled validation artifact | `true_view` is blank for all 100 rows; `predicted_view` is 50 frontal / 50 lateral. `results/view_check.csv` does not exist until it is scored. | Column value counts. | MED |
| `data/processed/image_views_zeroshot.csv` | Intermediate | Retained zero-shot view table; produced/consumed by `classify_views.py`, listed as a skip artifact in `run_all.py`. Not unused, but redundant with `image_views.csv` for runtime. | Code references. | LOW |
| `data/NLMCXR_png.tgz`, `data/NLMCXR_reports.tgz` | Source archives | Extracted directories exist; archives are unused at runtime. Keep for provenance/re-download, or remove to save ~1.3 GB (ignored by git). | No code references. | LOW |
| `data/NLMCXR_png/Thumbs.db` | OS junk | 60 KB Windows thumbnail cache; explains 7,471 directory entries for 7,470 images. | File listing. | LOW |
| `results/perf_single_query.json` | Manual measurement | Produced by a manual benchmark, not by `run_all.py`; documented in README/status. Useful but not reproducible from the runner. | Docs + run_all step list. | LOW |
| `results/rag_eval.csv`, `results/ragas_eval.csv` | Out-of-band evaluation | Not run by `run_all.py`; documented as separate commands. `ragas_eval.csv` depends on live provider keys and a small sample. | run_all steps; README. | LOW |

### 3.1 Files checked and found in use

- All 13 `thoraxrag-promo/assets/*` files are referenced by `thoraxrag-promo/index.html` (references counted: 1–2 each).
- All 9 `thoraxrag-promo/src/*` fragments are concatenated by `scripts/build.py`; `index.html` is the generated output.
- `models/*` (5 files) are referenced by `src/search.py`, `src/rag/*`, `src/embed/classify_views.py` or `run_all.py`.
- `data/embeddings/images_batch_*` (234 `.npy` + 234 id files) feed the `images` collection; they are generated but required to rebuild.
- `frontend/test/` is a real Vite input (`test/index.html`) for the diagnostics page.
- `opencode.json` and `.agents/plugins/upstash/` are agent-tooling configuration, not product code; they are tracked and unrelated to the app.

---

## 4. Images and media

| Group | Count | Size | Role |
|---|---:|---:|---|
| `data/NLMCXR_png/*.png` | 7,470 | 1,306.2 MB | Source chest X-rays (gitignored) |
| `data/NLMCXR_png/Thumbs.db` | 1 | 60 KB | Stray OS cache |
| `thoraxrag-promo/assets/*.jpg` | 12 | ~0.3 MB | Query + retrieved-case stills used by the promo (all referenced) |
| `thoraxrag-promo/assets/music.mp3` | 1 | 821.8 KB | Promo soundtrack (generated by `scripts/make_music.py`) |
| `thoraxrag-promo/export_frames/*.png` | 2,100 | 5,806.3 MB | Rendered promo frames (regenerable) |
| `thoraxrag-promo-1080p60.mp4` | 1 | 145.9 MB | Final promo video |
| `workbench-video/frames/_init.png` | 1 | 8.4 KB | First frame of an incomplete workbench render |
| `app/static/assets/*` (fonts/JS/CSS) | 6 | 0.9 MB | Built UI bundles, gitignored but required by tracked HTML |

No image file was found to be broken or missing among the promo assets; every referenced asset exists.

---

## 5. Plans and status

### 5.1 Plan documents

| Document | State |
|---|---|
| `xray_similar_case_retrieval_plan.md` | Original plan. Its deliverables checklist is still largely unchecked (`frozen labels/splits committed`, `HF Spaces demo`, `writeup`), but the actual implementation diverged deliberately: Vercel + FastAPI instead of HF Spaces, `configs/default.yaml` legacy paths instead of `labels.parquet`/`splits.json`, RAG added beyond the plan. |
| `PROJECT_STATUS.md` | Most complete current status. Plan traceability table marks: grounded report summary ✅, contrastive head ⬜, ROCOv2 ⬜, top-50 text reranker ⛔ dropped, second label source 🟡 scripts only, MIMIC-CXR ⛔ blocked, writeup 🟡 pending. |
| `Setup_Cloud_Guide.md` | Deployment runbook. Describes the frontend as "prebuilt into `app/static/` and committed", which the current `.gitignore`/git state contradicts (see §6). |
| `README.md` | Main documentation; current and detailed. |
| `DATA.md` | Dataset layout; still references legacy `labels.parquet` / `splits.json` artifacts. |

### 5.2 Status claims verified on 2026-12-16

| Claim (README/PROJECT_STATUS) | Result |
|---|---|
| `pytest -q` → 81 passed | ✅ **81 passed in 32.17 s** |
| `node --test tests/proxy.test.mjs` → 5 passed | ✅ **5 passed** |
| Frontend typecheck | ✅ `tsc --noEmit` clean |
| Frontend production build | ⏸ Not run (would rewrite `app/static/`) |
| `ruff check .` clean | ⚠️ Unverified locally: `ruff` is not installed in `.venv`; CI installs it |
| 3,851 indexed studies / 3,955 total / 104 without images | ✅ Matches metadata and parquet tables |
| Qdrant collections 7,470 / 2,112 / 3,955 / 3,851 | ✅ Matches `data/qdrant_local/meta.json` |
| Folds 792/768/794/805/796 | ✅ Matches `folds.csv` |
| Headline metrics 12.29 / 18.49 / 21.60 / 14.30 | ✅ Match `results/baselines.csv`, `diagnostics.csv` (via fusion), `projection.csv` |
| Repo state "pending commit" | ✅ Confirmed: productization work is uncommitted |

Environment observed: Python 3.12.10, Node v24.16.0, npm 11.13.0, scikit-learn 1.8.0, pandas 3.1.2, FastAPI 0.166.0.

---

## 6. Repository hygiene risks

### HIGH

1. **`git add -A` would stage ~6 GB of media and dependencies.** `thoraxrag-promo/` (5.95 GB, including 5.8 GB of frames and a 146 MB MP4) and `workbench-video/` (26 MB, including `node_modules`) are untracked **and not ignored**. Only `frontend/node_modules/`, `app/static/assets/` and `/.playwright-mcp/` have ignore rules.

2. **The tracked product UI references ignored assets.** `app/static/index.html` is tracked and modified, but `app/static/assets/` is ignored. A clean clone (or a Vercel deploy with no build step, as the guide instructs) serves HTML whose JS/CSS 404. Either the assets must be committed (contradicting `.gitignore`) or Vercel must run the frontend build (contradicting the guide).

3. **`/test/` breaks in a clean clone until the untracked build output is committed.** `app/static/test.html` is deleted but still tracked; `app/static/test/index.html` is untracked. `app/main.py` requires the latter.

4. **The frontend source is untracked.** `frontend/` (31 files) exists only locally. Losing the working copy loses the UI source.

### MED

5. **Docs vs. artifacts drift:** `DATA.md` and `configs/default.yaml` reference `labels.parquet` and `splits.json`, which the current pipeline does not produce; `configs/default.yaml` is not read by any code.
6. **Human validation artifacts are unfilled** (`hand_check.csv`, `view_check.csv`), so the precision/view-accuracy claims remain unmeasured even though the tooling is present.
7. **The working tree mixes finished work with scratch output**, making review of the 8 modified files harder than necessary (media frames, logs, caches, node_modules).

### LOW

8. Root caches (`__pycache__/`, `.pytest_cache/`, `.ruff_cache/`) and `.playwright-mcp/` scratch files.
9. `workbench-video/frames/` contains a single `_init.png`; `server.err`/`server.out`/`_check.ps1`/`_syntax_check.mjs` are leftovers.
10. `data/NLMCXR_png/Thumbs.db` and the two `.tgz` archives (~1.3 GB) are unused at runtime.

---

## 7. Privacy-sensitive local files

| File | Finding |
|---|---|
| `.env` | Exists, gitignored. Key **names only** were inspected: `QDRANT_URL`, `QDRANT_API_KEY`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `GROQ_API_KEY`, `GROQ_MODEL`, `HF_TOKEN`, `RATE_LIMIT_ENABLED`, `RATE_LIMIT_QUERIES`, `RATE_LIMIT_WINDOW_SECONDS`, `UPSTASH_REDIS_REST_URL`, `UPSTASH_REDIS_REST_TOKEN`. No values were read or printed. `APP_API_KEY`, `REQUIRE_API_KEY`, `COHERE_API_KEY`, `QDRANT_CLOUD_*` are not set locally, so the local server runs without API-key enforcement and with the local reranker. |
| `logs/rag.jsonl` | 782 records; **567 contain raw `question` and `answer` fields** (written under `RAG_LOG_CONTENT=true` at some point), while the latest records store only hashes. The file is gitignored, but it contains free-text questions/answers that may hold patient-like information. Recommend clearing or rotating it before sharing the machine/workspace, and keeping `RAG_LOG_CONTENT=false`. Content was not printed. |
| `logs/access.jsonl` | 385 records with method/path/route/status/duration/client IP/request id only; no query or body text. |
| `data/` | Contains de-identified public IU X-Ray data; gitignored. |

---

## 8. Recommended actions (not executed)

In priority order:

1. **Before any commit**, add ignore rules (or external storage) for:
   - `thoraxrag-promo/export_frames/`
   - `thoraxrag-promo/*.mp4`
   - `workbench-video/node_modules/`
   - `workbench-video/frames/`
   - `workbench-video/server.*`, `workbench-video/_*`
   and verify with `git status --short` that only intended files remain.
2. **Decide the frontend artifact strategy.** Either commit `frontend/` and `app/static/assets/` (and update `.gitignore`), or make the Vercel deployment run `npm ci && npm run build` and update `Setup_Cloud_Guide.md`. Right now the documented no-build deploy cannot work from a clean clone.
3. **Commit the static UI transition atomically:** `app/static/index.html`, new `app/static/test/index.html`, deletion of `app/static/test.html`, `app/main.py`, and the assets according to decision 2.
4. **Archive the promo media outside git** (or in a release/LFS), keeping only sources (`src/`, `scripts/`, `assets/`, `index.html`).
5. **Fill or explicitly park** the human validation checklists; delete the unfilled generated CSVs if they are not going to be used, or document them as parked.
6. **Reconcile legacy docs/config:** remove `configs/default.yaml`'s unused `labels_parquet`/`splits_json` entries or mark the file as documentation-only; update `DATA.md`.
7. **Clean scratch:** remove `workbench-video` leftovers and `.playwright-mcp/` dumps (both ignored or local-only), and the stray `Thumbs.db`.
8. **Privacy:** clear/rotate `logs/rag.jsonl` if the raw-content records are not needed; keep `RAG_LOG_CONTENT=false`.
9. **Before deploying**, set `APP_API_KEY` + `REQUIRE_API_KEY=true` in the backend environment and validate the Vercel proxy with `scripts/proxy_local.mjs` / `e2e_live.py`.
10. **Commit the finished productization work** (currently 8 modified + 1 deleted + 4 untracked paths) so the documented state matches the repository state.

---

## 9. Bottom line

The **product and scientific artifacts are in good shape**: 88 tracked files cover the full pipeline, models, frozen results, tests, API and docs; the test suite (81 passed), proxy tests (5 passed) and TypeScript typecheck pass; index metadata matches the documented corpus counts.

The **repository state is not yet clean or reproducible from a clone**: the UI source and required build outputs are untracked/ignored inconsistently, a tracked test page was deleted without its replacement being committed, and ~6 GB of generated media plus a `node_modules` tree sit untracked but unignored. These are packaging problems, not methodological ones, and they are all fixable with the actions in §8.
