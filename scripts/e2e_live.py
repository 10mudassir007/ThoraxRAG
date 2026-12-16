"""Live end-to-end checks against a running ThoraxRAG server.

Runs a small read-mostly matrix over the real HTTP surface: product UI, status,
studies, retrieval (study + upload), validation errors, refusal path, request-id
propagation and optional streaming / grounded-answer calls.

Usage (server launched separately with QDRANT_LOCAL_PATH set):

    python scripts/e2e_live.py --base-url http://127.0.0.1:7860

Point ``--base-url`` at the local Vercel-like proxy (scripts/proxy_local.mjs)
with ``--via-proxy`` to verify the same routes through the BFF proxy (the proxy
injects the key itself).  When the backend is protected, pass ``--api-key``
for direct calls.  The
default matrix consumes 2-3 rate-limited requests; ``--stream`` adds one and
``--ask`` adds one more.  Run against a server with rate limiting relaxed if
you need repeated runs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IMAGE = ROOT / "data" / "NLMCXR_png" / "CXR1_1_IM-0001-3001.png"


class Checks:
    def __init__(self) -> None:
        self.passed = 0
        self.failed: list[str] = []

    def check(self, name: str, condition: bool, detail: Any = "") -> bool:
        if condition:
            self.passed += 1
            print(f"PASS  {name}")
        else:
            self.failed.append(name)
            message = f"FAIL  {name}"
            if detail:
                message += f" — {detail}"
            print(message)
        return condition

    def finish(self) -> int:
        total = self.passed + len(self.failed)
        print(f"\n{self.passed}/{total} checks passed")
        if self.failed:
            print("Failed: " + ", ".join(self.failed))
            return 1
        return 0


def parse_sse(body: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in body.split("\n\n"):
        for line in block.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload:
                events.append(json.loads(payload))
    return events


def run(args: argparse.Namespace) -> int:
    checks = Checks()
    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    image_path = Path(args.image)

    with httpx.Client(
        base_url=args.base_url.rstrip("/"),
        headers=headers,
        timeout=httpx.Timeout(args.timeout, connect=15.0),
        follow_redirects=False,
    ) as client:
        # --- Product UI and liveness -------------------------------------
        home = client.get("/")
        checks.check("GET / returns product UI", home.status_code == 200, home.status_code)
        checks.check(
            "UI is HTML and branded",
            "text/html" in home.headers.get("content-type", "")
            and "ThoraxRAG" in home.text,
            home.headers.get("content-type"),
        )
        checks.check(
            "UI states supervised clinical decision support",
            "clinical decision support" in home.text.lower(),
        )
        checks.check("UI is not marked test-only", home.headers.get("x-test-only") is None)
        if args.via_proxy:
            # On Vercel `/` is a static file, not served by FastAPI middleware.
            print("SKIP  UI X-Request-ID (static Vercel front end; checked in direct mode)")
        else:
            checks.check("UI carries X-Request-ID", bool(home.headers.get("x-request-id")))
        checks.check(
            "UI reads /api/status, not /test/health",
            "/api/status" in home.text and "/test/health" not in home.text,
        )

        health = client.get("/healthz")
        if args.via_proxy:
            checks.check(
                "GET /healthz is not exposed through the proxy",
                health.status_code == 404,
                health.status_code,
            )
        else:
            checks.check(
                "GET /healthz is public liveness",
                health.status_code == 200 and health.json() == {"status": "ok"},
                health.text[:120],
            )

        # --- Demo auth guard ----------------------------------------------
        if args.expect_auth:
            anonymous = httpx.get(
                f"{args.base_url.rstrip('/')}/api/studies",
                timeout=15.0,
                headers={"X-API-Key": ""} if args.api_key else {},
            )
            checks.check(
                "direct /api without key is 401",
                anonymous.status_code == 401,
                anonymous.status_code,
            )
            checks.check(
                "401 response still carries X-Request-ID",
                bool(anonymous.headers.get("x-request-id")),
            )

        # --- Request id propagation ----------------------------------------
        traced = client.get("/api/studies", headers={"X-Request-ID": "e2e-live.trace-1"})
        if traced.status_code == 401 and not args.api_key:
            print("SKIP  API checks (401): pass --api-key or point --base-url at the proxy")
            return checks.finish()
        checks.check("GET /api/studies succeeds", traced.status_code == 200, traced.status_code)
        checks.check(
            "valid X-Request-ID is echoed",
            traced.headers.get("x-request-id") == "e2e-live.trace-1",
            traced.headers.get("x-request-id"),
        )
        invalid = client.get("/api/studies", headers={"X-Request-ID": "bad id !"})
        generated = invalid.headers.get("x-request-id", "")
        checks.check(
            "unsafe X-Request-ID is replaced",
            len(generated) == 32 and " " not in generated,
            generated,
        )
        checks.check(
            "Server-Timing header present",
            "app;dur=" in traced.headers.get("server-timing", ""),
            traced.headers.get("server-timing"),
        )

        # --- Status and studies --------------------------------------------
        status_response = client.get("/api/status")
        checks.check("GET /api/status succeeds", status_response.status_code == 200, status_response.status_code)
        status_body = status_response.json() if status_response.status_code == 200 else {}
        checks.check(
            "status has index metadata and no test-only marker",
            status_body.get("status") == "ok"
            and bool(status_body.get("index_version"))
            and int(status_body.get("points") or 0) > 0
            and "test_only" not in status_body
            and status_body.get("request_id") == status_response.headers.get("x-request-id"),
            status_body.get("index_version"),
        )
        checks.check(
            "status reports RAG provider/config",
            isinstance(status_body.get("rag"), dict)
            and status_body["rag"].get("endpoint") == "/api/ask",
        )

        studies_response = client.get("/api/studies")
        checks.check("GET /api/studies succeeds", studies_response.status_code == 200, studies_response.status_code)
        studies_body = studies_response.json() if studies_response.status_code == 200 else {}
        studies = studies_body.get("studies") or []
        checks.check(
            "studies list non-empty",
            int(studies_body.get("count") or 0) > 0 and len(studies) > 0,
            studies_body.get("count"),
        )
        if not studies:
            return checks.finish()

        study_id = studies[0]["study_id"]
        detail = client.get(f"/api/studies/{study_id}")
        checks.check("GET /api/studies/{id} succeeds", detail.status_code == 200, detail.status_code)
        query = detail.json().get("query", {}) if detail.status_code == 200 else {}
        checks.check(
            "study detail has labels, report, images",
            isinstance(query.get("labels"), list)
            and "findings" in query
            and "impression" in query
            and len(query.get("images") or []) >= 1,
        )
        images = query.get("images") or []
        if images:
            image_response = client.get(images[0]["url"])
            checks.check(
                "GET /api/images/{id} serves PNG",
                image_response.status_code == 200
                and "image/" in image_response.headers.get("content-type", "")
                and len(image_response.content) > 100,
                image_response.headers.get("content-type"),
            )
        checks.check(
            "unknown study detail is 404",
            client.get("/api/studies/ZZZ_NOPE").status_code == 404,
        )

        # --- Retrieval ------------------------------------------------------
        search = client.post("/api/search/study", json={"study_id": study_id, "k": 3})
        checks.check("POST /api/search/study succeeds", search.status_code == 200, search.status_code)
        search_body = search.json() if search.status_code == 200 else {}
        results = search_body.get("results") or []
        checks.check(
            "study search returns up to k results, none is the query",
            len(results) >= 1
            and len(results) <= 3
            and all(r.get("study_id") != study_id for r in results),
            [r.get("study_id") for r in results],
        )
        checks.check(
            "search response echoes request id",
            search_body.get("request_id", search.headers.get("x-request-id"))
            == search.headers.get("x-request-id"),
        )

        if not image_path.is_file():
            checks.check("fixture image available for upload search", False, str(image_path))
        else:
            upload = client.post(
                "/api/search/images",
                files={"files": (image_path.name, image_path.read_bytes(), "image/png")},
                data={"k": "3"},
            )
            checks.check("POST /api/search/images succeeds", upload.status_code == 200, upload.status_code)
            upload_body = upload.json() if upload.status_code == 200 else {}
            checks.check(
                "upload search returns results and no query labels",
                len(upload_body.get("results") or []) >= 1
                and upload_body.get("query", {}).get("labels") is None,
            )
            checks.check(
                "upload search carries X-Request-ID",
                bool(upload.headers.get("x-request-id")),
            )
            bad_upload = client.post(
                "/api/search/images",
                files={"files": ("notes.txt", b"not an image", "text/plain")},
            )
            checks.check(
                "unsupported upload type is 400",
                bad_upload.status_code == 400,
                bad_upload.status_code,
            )

        # --- Refusal path (no LLM call) ------------------------------------
        refused = client.post(
            "/api/ask", data={"question": "Should I take antibiotics for this?"}
        )
        checks.check("POST /api/ask succeeds", refused.status_code == 200, refused.status_code)
        refused_body = refused.json() if refused.status_code == 200 else {}
        checks.check(
            "unsafe question is refused",
            refused_body.get("status") == "refused"
            and refused_body.get("refusal_reason") == "unsafe_question",
            refused_body.get("refusal_reason"),
        )
        checks.check(
            "ask response carries request id",
            bool(refused_body.get("request_id"))
            and refused_body.get("request_id") == refused.headers.get("x-request-id"),
        )

        # --- Optional SSE stream -------------------------------------------
        if args.stream:
            stream_question = "Do similar cases show cardiomegaly?"
            if args.stream == "study":
                stream_question = "Do cases similar to this study show cardiomegaly?"
            with client.stream(
                "POST",
                "/api/ask/stream",
                data={"question": stream_question}
                | ({"study_id": study_id} if args.stream == "study" else {}),
            ) as stream:
                checks.check(
                    "POST /api/ask/stream returns SSE",
                    stream.status_code == 200
                    and "text/event-stream" in stream.headers.get("content-type", ""),
                    stream.headers.get("content-type"),
                )
                stream_body = "".join(stream.iter_text())
            events = parse_sse(stream_body)
            types = [event.get("type") for event in events]
            final_events = [event for event in events if event.get("type") == "final"]
            checks.check(
                "SSE ends with a final event and no error",
                bool(final_events) and "error" not in types,
                types[-5:],
            )
            if final_events:
                final_result = final_events[-1]["result"]
                tokens = "".join(
                    event.get("text", "") for event in events if event.get("type") == "token"
                )
                checks.check(
                    "SSE final status is valid",
                    final_result.get("status") in {"answered", "retrieval_only", "refused"},
                    final_result.get("status"),
                )
                if final_result.get("status") == "answered":
                    checks.check(
                        "SSE tokens reconstruct the final answer",
                        tokens == final_result.get("answer"),
                    )
                checks.check(
                    "SSE final carries request id",
                    bool(final_result.get("request_id")),
                )

        # --- Optional grounded answer (consumes one query + LLM call) ------
        if args.ask:
            asked = client.post(
                "/api/ask",
                data={
                    "question": "Do cases similar to this study show cardiomegaly?",
                    "study_id": study_id,
                },
            )
            checks.check("grounded /api/ask succeeds", asked.status_code == 200, asked.status_code)
            asked_body = asked.json() if asked.status_code == 200 else {}
            checks.check(
                "grounded answer has sections and valid status",
                asked_body.get("status") in {"answered", "retrieval_only", "refused"}
                and isinstance(asked_body.get("sections"), list)
                and len(asked_body.get("sections") or []) >= 1,
                asked_body.get("status"),
            )
            print(
                "      ask status:",
                asked_body.get("status"),
                "| generator:",
                asked_body.get("generator"),
                "| request_id:",
                asked_body.get("request_id"),
            )

    return checks.finish()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.getenv("E2E_BASE_URL", "http://127.0.0.1:7860"))
    parser.add_argument("--api-key", default=os.getenv("APP_API_KEY", ""))
    parser.add_argument("--expect-auth", action="store_true", help="verify direct anonymous /api calls return 401")
    parser.add_argument(
        "--via-proxy",
        action="store_true",
        help="base URL is the Vercel-like front end (static /, no /healthz, proxy injects key)",
    )
    parser.add_argument("--image", default=str(DEFAULT_IMAGE))
    parser.add_argument(
        "--stream",
        nargs="?",
        const="text",
        choices=["text", "study"],
        help="also exercise POST /api/ask/stream (text-only by default, or include the study)",
    )
    parser.add_argument(
        "--ask",
        action="store_true",
        help="also exercise a grounded /api/ask call (uses one rate-limit slot and possibly an LLM call)",
    )
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
