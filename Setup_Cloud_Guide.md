# Cloud Deployment & Security Guide (Vercel + FastAPI Cloud)

This guide explains how to deploy **ThoraxRAG** as a supervised clinical
decision-support demo: the product UI at `/` talks only to the Vercel BFF
proxy, and the FastAPI backend is protected by a shared server-side key plus a
per-IP query quota. There are **no user accounts** — this is a demo identity
model (shared key + IP quota), not a login system.

> **Intended use and deployment gate.** ThoraxRAG is intended for **clinical
> assistance under human expert supervision**: it retrieves similar past IU
> X-Ray cases for a qualified clinician to review while forming their own
> assessment. It does not diagnose and is not a cleared medical device. Public
> demo deployment is fine, but actual clinical use requires local validation, a
> reader study, clinical governance/IRB approval and — where applicable —
> regulatory clearance (e.g. FDA 510(k) or EU MDR). See §7.

---

## 1. Architecture Overview

```mermaid
flowchart LR
    U["Public Browser"] -->|"GET / (product UI)<br/>POST /api/ask (no X-API-Key)"| V["Vercel<br/>Static UI + /api/proxy.js"]
    V -->|"Adds X-API-Key (server env)<br/>+ X-Forwarded-For + X-Request-ID"| F["FastAPI Cloud<br/>app/main.py + app/security.py"]
    F -->|"5 queries / IP / 24h<br/>headers on success"| R["Upstash Redis<br/>(or in-memory fallback)"]
    F --> Q["Qdrant Cloud + Gemini / Groq / Cohere"]
    F --> L["logs/access.jsonl + logs/rag.jsonl<br/>(linked by request_id)"]
```

### Why this is secure

- **Vercel acts as a BFF (Backend-for-Frontend) proxy** via [`api/proxy.js`](api/proxy.js) and [`vercel.json`](vercel.json).
- The browser only talks to your Vercel domain (`/` and `/api/...`). It **never** receives `BACKEND_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `COHERE_API_KEY`, or `QDRANT_API_KEY`.
- **FastAPI Cloud** rejects any request to `/api/*` or `/test/health` that does not include the secret `X-API-Key` header (`401 Unauthorized`), so nobody can bypass Vercel and hit your backend directly.
- **The proxy only forwards product API paths** (`api/...`); any other `target` (including `test/health`, traversal attempts or paths outside `/api/`) is rejected with `400`. Unsupported HTTP methods get `405`.
- **Rate limiting** (`5` queries per IP per `86400` seconds) is enforced in [`app/security.py`](app/security.py) **only** on expensive endpoints (`POST /api/search/study`, `POST /api/search/images`, `POST /api/ask`, `POST /api/ask/stream`). Loading the page, study list, status and result thumbnails (`GET /api/studies`, `GET /api/status`, `GET /api/images/{id}`) does **not** burn the 5-query budget. Allowed limited requests carry `X-RateLimit-Limit`, `X-RateLimit-Remaining` and `X-RateLimit-Reset`; blocked requests return `429` with `Retry-After`.
- **Demo identity, not accounts.** There are no user accounts, login or per-user quota. Abuse control is a single shared server-side API key plus the per-IP quota. If you need per-user accountability, add an identity layer before clinical deployment.
- **Traceability without a database.** Every response carries `X-Request-ID` (a valid incoming header is reused; anything else is replaced with a fresh 32-char hex id) and `Server-Timing`. Each non-probe request appends one JSON line to `logs/access.jsonl` (method, path, route template, status, duration, client IP — never question or body text). `logs/rag.jsonl` records the same `request_id` plus `question_sha256` and `answer_sha256` (raw text only if `RAG_LOG_CONTENT=true`), so one answer can be traced from the response header to both logs.

---

## 2. Generate Your Shared API Key

Generate a strong random key locally:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Keep this value—you will paste the **exact same value** into:
- **FastAPI Cloud** as `APP_API_KEY`
- **Vercel** as `BACKEND_API_KEY`

---

## 3. Deploy the Backend on FastAPI Cloud

> **Important:** Because [`pyproject.toml`](pyproject.toml) includes `torch`, `open-clip-torch`, and `sentence-transformers`, the Python backend must run on **FastAPI Cloud** (or a container host), not Vercel's 250 MB serverless functions.

### 3.1. Start command & health check
- **Entrypoint:** `app.main:app`
- **Health check path:** `/healthz` (returns `{"status": "ok"}` with no auth and no internal diagnostics)

### 3.2. Required Environment Variables (FastAPI Cloud)

Set these in your FastAPI Cloud project settings:

```ini
# --- Security & proxy (demo identity: shared key + IP quota, no accounts) ---
APP_API_KEY=<paste-your-generated-secret-here>
REQUIRE_API_KEY=true
TRUST_PROXY_HEADERS=true
# Disables only the test-only routes GET /test, /test/, /test/health (-> 404).
# The product UI at / and every /api/* route keep working.
ENABLE_TEST_UI=false
# Leave CORS_ORIGINS empty when using the Vercel BFF proxy (same-origin)
CORS_ORIGINS=

# --- Per-IP Rate Limiting (5 queries / 24h) ---
RATE_LIMIT_ENABLED=true
RATE_LIMIT_QUERIES=5
RATE_LIMIT_WINDOW_SECONDS=86400

# --- Recommended: Upstash Redis REST for persistent rate limits across restarts ---
# Create a free Redis DB at https://console.upstash.com/ and copy REST URL + Token
UPSTASH_REDIS_REST_URL=
UPSTASH_REDIS_REST_TOKEN=

# --- Traceability (request ids shared by access log and RAG audit log) ---
ACCESS_LOG_ENABLED=true
ACCESS_LOG_PATH=logs/access.jsonl

# --- Vector DB & Models ---
QDRANT_URL=<your-qdrant-cloud-url>
QDRANT_API_KEY=<your-qdrant-cloud-api-key>

# --- LLM & Reranker (set at least one LLM provider) ---
GEMINI_API_KEY=<your-gemini-key>
GEMINI_MODEL=gemini-2.5-flash
GROQ_API_KEY=<your-groq-key>
GROQ_MODEL=llama-3.3-70b-versatile
COHERE_API_KEY=<your-cohere-key>
RERANK_PROVIDER=auto

# --- Privacy ---
RAG_LOG_CONTENT=false
```

> [!TIP]
> Also set a **monthly/daily spend or quota cap** in your Google AI Studio (Gemini), Groq, and Cohere dashboards as a billing safety net.

> [!NOTE]
> On ephemeral hosts `logs/access.jsonl` and `logs/rag.jsonl` live on the
> instance filesystem (or point `ACCESS_LOG_PATH` at a mounted volume). Both
> files are gitignored and contain no raw question/answer text by default.
> Request ids are also emitted to the structured access logger, so a hosted log
> drain can capture them without the local files.

---

## 4. Deploy the Frontend + BFF Proxy on Vercel

The repository already includes [`vercel.json`](vercel.json) and [`api/proxy.js`](api/proxy.js) at the root.

1. Import this Git repository into **Vercel**.
2. Keep the **Framework Preset** as `Other` (no build step required—Vercel serves [`app/static/index.html`](app/static/index.html) at `/` and runs [`api/proxy.js`](api/proxy.js) as a Node.js Serverless Function).
3. In **Vercel → Project → Settings → Environment Variables**, add:

   | Name | Value | Notes |
   | :--- | :--- | :--- |
   | `FASTAPI_BACKEND_URL` | `https://your-service.fastapicloud.dev` | Your FastAPI Cloud URL (no trailing slash) |
   | `BACKEND_API_KEY` | `<same-secret-as-APP_API_KEY>` | Server-only; **never** prefix with `NEXT_PUBLIC_` or `VITE_` |

4. Deploy. `vercel.json` routes only:
   - `/` → [`app/static/index.html`](app/static/index.html) (product UI; not test-only)
   - `/api/*` → [`api/proxy.js`](api/proxy.js) (injects `X-API-Key` server-side, forwards `X-Request-ID` and streams SSE with `maxDuration: 60`)
   - Security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`) are applied to every response.
   - `/test/*` is **not** rewritten or proxied on Vercel — only the product UI and product API are exposed.

The product UI calls `GET /api/status` for its footer (index version, Qdrant target, RAG provider/confidence configuration); it no longer reads `/test/health`.

---

## 5. Verify Security & Rate Limiting

After both deployments are live:

1. **Direct backend access without key must fail (`401`):**
   ```bash
   curl -i https://your-service.fastapicloud.dev/api/studies
   # Expected: HTTP/1.1 401 Unauthorized (and an X-Request-ID header)
   ```
2. **Backend health probe stays public (`200`):**
   ```bash
   curl -i https://your-service.fastapicloud.dev/healthz
   # Expected: HTTP/1.1 200 OK {"status":"ok"}
   ```
3. **Test-only diagnostics are disabled on the backend:**
   ```bash
   curl -i -H "X-API-Key: $APP_API_KEY" https://your-service.fastapicloud.dev/test/health
   # Expected: HTTP/1.1 404 Not Found when ENABLE_TEST_UI=false
   # The product UI at / and /api/status still work (with the key for API routes).
   ```
4. **Browser DevTools check:**
   - Open your Vercel URL in an incognito window with **DevTools → Network** open.
   - Run a search or ask a question.
   - Inspect the request headers to `/api/ask` or `/api/search/study`: confirm there is **no** `X-API-Key` header, and searching for your secret in Sources/Network returns **0 matches**.
   - Confirm responses carry `X-Request-ID`, and rate-limited routes carry `X-RateLimit-Limit/Remaining/Reset` on success.
5. **5-query rate limit check:**
   - Run 5 queries from the Vercel UI.
   - On the 6th query, you should receive `429 Too Many Requests` (`Demo rate limit reached (5 queries per 86400s). Please try again later.`) with `Retry-After`.
6. **Automated live matrix (optional, local or deployed):**
   ```bash
   # direct backend (key required if APP_API_KEY is set)
   python scripts/e2e_live.py --base-url https://your-service.fastapicloud.dev \
     --api-key <key> --expect-auth --stream

   # through Vercel (no key in browser; proxy injects it)
   python scripts/e2e_live.py --base-url https://your-vercel-app.vercel.app \
     --stream --ask
   ```
   The script checks the product UI, `/healthz`, `/api/status`, studies/images,
   study + upload search, upload validation, the refusal path, request-id
   propagation and (optionally) SSE streaming and a grounded answer. It exits
   non-zero if any check fails.

> **What was actually verified in this repository:** the proxy's allow-list,
> key injection, request-id forwarding, error mapping and SSE pass-through are
> covered by `node --test tests/proxy.test.mjs`; the FastAPI HTTP surface is
> covered by `tests/test_e2e.py`; and the full path (product UI → local
> Vercel-like proxy → FastAPI with Qdrant + real retrieval) was exercised
> locally with `scripts/proxy_local.mjs` and `scripts/e2e_live.py`. A **real**
> Vercel / FastAPI Cloud deployment was not verified here because no cloud
> credentials or deployment access were available in this workspace.

---

## 6. Local Development

For local development, leave `APP_API_KEY` empty in `.env` (see [`.env.example`](.env.example)):

```powershell
$env:QDRANT_LOCAL_PATH = "data/qdrant_local"
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 7860
```

Open <http://127.0.0.1:7860/> for the product UI. `/test/` is the separate
test-only diagnostics page; set `ENABLE_TEST_UI=false` to make it return 404.

To test API key enforcement locally:

```powershell
$env:APP_API_KEY = "local-test-secret"
$env:REQUIRE_API_KEY = "true"
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 7860
```

To exercise the Vercel BFF locally against that backend (emulates the rewrites
in `vercel.json` and runs the real `api/proxy.js` handler):

```powershell
$env:FASTAPI_BACKEND_URL = "http://127.0.0.1:7860"
$env:BACKEND_API_KEY = "local-test-secret"
node scripts/proxy_local.mjs   # listens on http://127.0.0.1:8787

# in another terminal — no API key needed; the proxy injects it
.venv\Scripts\python.exe scripts\e2e_live.py --base-url http://127.0.0.1:8787 --stream
```

Automated checks:

```powershell
$env:PYTHONPATH = "."
.venv\Scripts\python.exe -m pytest -q     # unit, API and in-process E2E
node --test tests/proxy.test.mjs          # BFF proxy tests
```

---

## 7. Clinical Governance Gate and Data Limitations

### Deployment gate for clinical use

ThoraxRAG is a **clinical decision-support prototype for supervised use** — a
qualified clinician reviews the retrieved similar cases and grounded summary as
a reference and remains responsible for the assessment. It is **not** a
diagnostic system, does not recommend treatment, and must not be used
autonomously or by patients. Before any use in patient care, all of the
following are required and none is in place today:

1. **Local validation** on the intended population, scanner and acquisition
   protocol, with pre-registered endpoints and prospective or external
   evaluation.
2. **Reader study** (or equivalent evidence) showing that clinicians using the
   tool make better or equally safe decisions than without it, including
   measures of time, trust/calibration and automation bias.
3. **Clinical governance / IRB approval**, data protection and privacy review,
   and an incident-reporting and post-market monitoring plan.
4. **Regulatory clearance** where applicable (for example FDA 510(k), EU MDR
   CE marking, or the local equivalent). Until cleared, the system must not be
   marketed for diagnosis or autonomous clinical decision-making.

### Data limitations to disclose

- **Single-institution dataset.** The index is built solely on **IU X-Ray**
  (Open-i / Indiana University Chest X-ray Collection): one institution, one
  acquisition era, one report style. Performance on other populations,
  scanners or institutions is unknown.
- **Proxy labels.** The 17 tracked finding labels are derived from MeSH terms
  plus negation-aware text rules, not from radiologist adjudication. `normal`
  and `other_abnormal` are fallback buckets with no MeSH mapping, and label
  precision has not been measured on a completed human sample.
- **No external cross-dataset validation.** Neither **MIMIC-CXR** (requires
  credentialing/DUA and was not available here) nor **ROCOv2** has been used,
  so there is no cross-dataset check of retrieval quality or label validity.
- **104 of 3,955 studies have no image on disk** and cannot be retrieved;
  the index contains 3,851 image-backed studies.
- **Retrieval quality is modest and label-dependent.** In the frozen
  evaluation, a query finding appears in 21.6% of its top-10 results (chance
  9.5%); rare findings (`nodule_mass`, `other_abnormal`) remain near chance.
  Similarity scores are model-space similarity, not probabilities of disease.
- **Real-world data drift and safety reporting** have not been measured; a
  deployed demo must keep the supervised-use disclaimer visible and record
  feedback through clinical governance channels.
