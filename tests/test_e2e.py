"""End-to-end HTTP tests over the real FastAPI app with a deterministic fixture.

These exercise the full HTTP surface (routing, middleware, multipart parsing,
SSE framing, auth, rate limiting, request tracing) without the ML stack, dataset
or Qdrant: the corpus, search, status and RAG pipeline are replaced by small
in-memory stubs.  CI runs this file with the light test stack.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("PIL")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from src.rag.corpus import ImageRef, RagCorpus, StudyMeta  # noqa: E402


def _png_bytes(path: Path) -> bytes:
    Image.new("RGB", (8, 8), (120, 120, 120)).save(path, format="PNG")
    return path.read_bytes()


@pytest.fixture()
def env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import app.main as main

    img_a = tmp_path / "a.png"
    img_b = tmp_path / "b.png"
    bytes_a = _png_bytes(img_a)
    _png_bytes(img_b)

    corpus = RagCorpus(
        studies={
            "CXR1": StudyMeta(
                study_id="CXR1",
                fold=0,
                labels=("cardiomegaly",),
                findings="Enlarged cardiac silhouette.",
                impression="Cardiomegaly.",
                images=(ImageRef("IMG1", "frontal", img_a),),
            ),
            "CXR2": StudyMeta(
                study_id="CXR2",
                fold=1,
                labels=("cardiomegaly", "effusion"),
                findings="Enlarged heart with small effusion.",
                impression="Cardiomegaly and effusion.",
                images=(ImageRef("IMG2", "frontal", img_b),),
            ),
        },
        label_names=("cardiomegaly", "effusion"),
        base_counts={"cardiomegaly": 2, "effusion": 1},
        n_studies=2,
        studies_total=3,
        studies_without_images=1,
    )

    class _FakeCollection:
        config = type(
            "Config",
            (),
            {
                "metadata": {"index_version": "proj-test"},
                "params": type(
                    "Params", (), {"vectors": type("V", (), {"size": 17, "distance": "Distance.COSINE", "distance_name": "cosine"})()}
                )(),
            },
        )()

    class _FakeClient:
        def count(self, *_args, **_kwargs):
            return type("Count", (), {"count": 2})()

        def get_collection(self, *_args, **_kwargs):
            return _FakeCollection()

    def fake_search(paths, k=10, exclude_study_id=None):
        studies = [s for sid, s in corpus.studies.items() if sid != exclude_study_id]
        return [
            {
                "study_id": study.study_id,
                "score": 0.9 - 0.1 * index,
                "labels": list(study.labels),
                "fold": study.fold,
                "findings": study.findings,
                "impression": study.impression,
            }
            for index, study in enumerate(studies[:k])
        ]

    def case(study_id: str, section: str, score: float) -> dict:
        study = corpus.studies[study_id]
        return {
            "study_id": study_id,
            "score": score,
            "rerank_score": score,
            "section": section,
            "labels": list(study.labels),
            "fold": study.fold,
            "findings": study.findings,
            "impression": study.impression,
            "images": [{"image_id": image.image_id, "view": image.view} for image in study.images],
        }

    def stats_block(n_cases: int) -> dict:
        return {
            "n_cases": n_cases,
            "labels": [
                {"label": "cardiomegaly", "count": n_cases, "fraction": 1.0, "base_rate": 1.0},
                {"label": "effusion", "count": 0, "fraction": 0.0, "base_rate": 0.5},
            ],
        }

    def fake_rag_result(question, *, image_paths=None, study_id=None, allow_template_fallback=False, compute_confidence=True):
        result = {
            "question": question,
            "status": "refused",
            "refusal_reason": None,
            "message": "",
            "answer": None,
            "citations": [],
            "sections": [],
            "stats": [],
            "verification": None,
            "generator": None,
            "llm_fallback_from": None,
            "confidence": None,
            "query": {
                "study_id": study_id,
                "n_images": len(image_paths or []),
                "arms": ["text"],
            },
            "corpus": {
                "n_studies": corpus.n_studies,
                "studies_total": corpus.studies_total,
                "studies_without_images": corpus.studies_without_images,
                "summary": "2 image-backed studies",
            },
        }
        lowered = question.lower()
        if any(word in lowered for word in ("antibiotic", "diagnose", "this patient", "should i")):
            result.update(
                status="refused",
                refusal_reason="unsafe_question",
                message="This system cannot answer questions about diagnosis or treatment.",
            )
            return result
        if "france" in lowered:
            result.update(
                status="refused",
                refusal_reason="weak_retrieval",
                message="The question does not match the retrieved reports closely enough.",
            )
            return result

        sections = [
            {
                "section": "text",
                "title": "Cases whose reports match your description",
                "n_cases": 1,
                "cases": [case("CXR2", "text", 0.82)],
                "stats": stats_block(1),
            }
        ]
        if study_id or image_paths:
            result["query"]["arms"] = ["image", "text"]
            sections.insert(
                0,
                {
                    "section": "image",
                    "title": "Cases visually similar to your image/study",
                    "n_cases": 1,
                    "cases": [case("CXR2", "image", 0.93)],
                    "stats": stats_block(1),
                },
            )
        answer = "In the retrieved cases, 1 of 1 similar cases has cardiomegaly [CXR2]."
        result.update(
            status="answered",
            answer=answer,
            citations=["CXR2"],
            sections=sections,
            stats=[section["stats"] for section in sections],
            verification={"citations": ["CXR2"], "unsupported_sentence_rate": 0.0},
            generator="gemini",
            confidence={
                "score": 0.9,
                "method": "heuristic",
                "components": {"verification": 1.0},
            },
        )
        return result

    def fake_rag_ask(question, *, image_paths=None, study_id=None, request_id=None):
        return fake_rag_result(question, image_paths=image_paths, study_id=study_id)

    def fake_rag_ask_stream(question, *, image_paths=None, study_id=None, request_id=None):
        result = fake_rag_result(question, image_paths=image_paths, study_id=study_id)
        if result["status"] != "answered":
            yield {"type": "final", "result": result}
            return
        yield {
            "type": "sections",
            "query": result["query"],
            "corpus": result["corpus"],
            "sections": result["sections"],
            "stats": result["stats"],
        }
        yield {"type": "start", "generator": result["generator"], "fallback_from": None}
        answer = result["answer"]
        for chunk in (answer[:24], answer[24:]):
            if chunk:
                yield {"type": "token", "text": chunk}
        yield {"type": "final", "result": result}

    monkeypatch.setattr(main, "get_rag_corpus", lambda: corpus)
    monkeypatch.setattr(main, "_image_path_lookup", lambda: {"IMG1": img_a, "IMG2": img_b})
    monkeypatch.setattr(main, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(main, "get_label_share_stats", lambda: None)
    monkeypatch.setattr(main, "rag_ask", fake_rag_ask)
    monkeypatch.setattr(main, "rag_ask_stream", fake_rag_ask_stream)
    monkeypatch.setattr(main, "_target_description", lambda: "local test store")
    monkeypatch.setattr(main.search_mod, "search", fake_search)
    monkeypatch.setattr(
        main.search_mod,
        "load_projection",
        lambda: {
            "index_version": "proj-test",
            "sklearn_version": "1.8.0",
            "created_at": "2026-12-16",
        },
    )
    monkeypatch.setattr(main.search_mod, "load_encoder", lambda: None)
    monkeypatch.setattr(main.search_mod, "get_client", lambda: _FakeClient())
    monkeypatch.setattr(main.search_mod, "_client_state", None)
    monkeypatch.setattr(main.search_mod, "_encoder", None)

    monkeypatch.delenv("APP_API_KEY", raising=False)
    monkeypatch.delenv("REQUIRE_API_KEY", raising=False)
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "false")
    monkeypatch.setenv("ENABLE_TEST_UI", "true")
    monkeypatch.setenv("TRUST_PROXY_HEADERS", "false")
    monkeypatch.setenv("ACCESS_LOG_PATH", str(tmp_path / "access.jsonl"))

    from app.security import _MEMORY_LIMITER

    _MEMORY_LIMITER._buckets.clear()
    yield {"client": TestClient(main.app), "main": main, "png": bytes_a, "tmp": tmp_path}
    _MEMORY_LIMITER._buckets.clear()


def _events(body: str) -> list[dict]:
    return [
        json.loads(line[6:])
        for line in body.splitlines()
        if line.startswith("data: ")
    ]


def test_product_ui_and_test_surface(env) -> None:
    client = env["client"]

    home = client.get("/")
    assert home.status_code == 200
    assert "text/html" in home.headers["content-type"]
    assert "ThoraxRAG" in home.text
    assert "clinical decision support" in home.text.lower()
    assert "test ui" not in home.text.lower()
    assert "/test/health" not in home.text
    assert "/api/status" in home.text
    assert home.headers.get("x-test-only") is None
    assert home.headers.get("x-request-id")
    assert "app;dur=" in home.headers.get("server-timing", "")

    test_page = client.get("/test/")
    assert test_page.status_code == 200
    assert test_page.headers.get("x-test-only") == "true"
    assert test_page.headers.get("cache-control") == "no-store"
    assert "/test/health" in test_page.text

    redirect = client.get("/test", follow_redirects=False)
    assert redirect.status_code in (302, 307)
    assert redirect.headers["location"] == "/test/"

    health = client.get("/test/health")
    assert health.status_code == 200
    assert health.headers.get("x-test-only") == "true"
    body = health.json()
    assert body["status"] == "ok"
    assert body["test_only"] is True
    assert body["index_version"] == "proj-test"
    assert body["collection"] == "studies_proj"
    assert body["points"] == 2
    assert body["rag"]["endpoint"] == "/api/ask"
    assert "max_workers" in body["rag"]["confidence_jobs"]

    status = client.get("/api/status")
    assert status.status_code == 200
    assert status.headers.get("x-test-only") is None
    status_body = status.json()
    assert "test_only" not in status_body
    assert status_body["status"] == "ok"
    assert status_body["index_version"] == "proj-test"
    assert status_body["request_id"] == status.headers["x-request-id"]

    assert client.get("/favicon.ico").status_code == 204
    assert client.get("/healthz").status_code == 200
    assert client.get("/openapi.json").status_code == 200
    assert client.get("/docs").status_code == 200


def test_enable_test_ui_false_disables_only_test_routes(env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENABLE_TEST_UI", "false")
    client = env["client"]

    home = client.get("/")
    assert home.status_code == 200
    assert home.headers.get("x-test-only") is None
    for path in ("/test", "/test/", "/test/health"):
        assert client.get(path).status_code == 404, path
    assert client.get("/api/status").status_code == 200
    assert client.get("/api/studies").status_code == 200


def test_studies_search_and_images(env) -> None:
    client = env["client"]
    png = env["png"]

    studies = client.get("/api/studies")
    assert studies.status_code == 200
    payload = studies.json()
    assert payload["count"] == 2
    assert [s["study_id"] for s in payload["studies"]] == ["CXR1", "CXR2"]

    detail = client.get("/api/studies/cxr1")
    assert detail.status_code == 200
    query = detail.json()["query"]
    assert query["labels"] == ["cardiomegaly"]
    assert query["images"][0]["url"] == "/api/images/IMG1"
    assert client.get("/api/studies/NOPE").status_code == 404

    search = client.post("/api/search/study", json={"study_id": "CXR1", "k": 5})
    assert search.status_code == 200
    results = search.json()["results"]
    assert [r["study_id"] for r in results] == ["CXR2"]
    assert all(r["study_id"] != "CXR1" for r in results)
    assert results[0]["images"][0]["url"] == "/api/images/IMG2"
    assert results[0]["shared_labels"] == ["cardiomegaly"]
    assert client.post("/api/search/study", json={"study_id": "NOPE", "k": 5}).status_code == 404
    assert client.post("/api/search/study", json={"study_id": "CXR1", "k": 0}).status_code == 422
    assert client.post("/api/search/study", json={"study_id": "CXR1", "k": 99}).status_code == 422
    assert client.post("/api/search/study", json={}).status_code == 422

    upload = client.post(
        "/api/search/images",
        files=[("files", ("query.png", png, "image/png"))],
        data={"k": "3"},
    )
    assert upload.status_code == 200
    upload_body = upload.json()
    assert upload_body["query"]["labels"] is None
    assert len(upload_body["results"]) == 2
    assert upload_body["results"][0]["images"][0]["url"] == "/api/images/IMG1"
    assert (
        client.post(
            "/api/search/images",
            files=[("files", ("a.txt", b"hello", "text/plain"))],
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/search/images",
            files=[("files", ("bad.png", b"not-an-image", "image/png"))],
        ).status_code
        == 400
    )
    three = [("files", (f"{i}.png", png, "image/png")) for i in range(3)]
    assert client.post("/api/search/images", files=three).status_code == 400
    assert client.post("/api/search/images").status_code == 422

    image = client.get("/api/images/IMG1")
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/png"
    assert client.get("/api/images/nope").status_code == 404


def test_ask_contract_refusals_and_uploads(env) -> None:
    client = env["client"]
    png = env["png"]

    ask = client.post(
        "/api/ask",
        data={"question": "Do cases similar to this study show cardiomegaly?", "study_id": "CXR1"},
    )
    assert ask.status_code == 200
    body = ask.json()
    assert body["status"] == "answered"
    assert body["generator"] == "gemini"
    assert body["citations"] == ["CXR2"]
    assert body["request_id"] == ask.headers["x-request-id"]
    assert body["sections"][0]["section"] == "image"
    assert body["sections"][0]["cases"][0]["images"][0]["url"] == "/api/images/IMG2"
    assert isinstance(body["confidence"], dict)

    text_only = client.post(
        "/api/ask", data={"question": "Do similar cases show cardiomegaly?"}
    )
    assert text_only.status_code == 200
    assert any(section["section"] == "text" for section in text_only.json()["sections"])

    refused = client.post(
        "/api/ask", data={"question": "Should I take antibiotics for this?"}
    )
    assert refused.status_code == 200
    assert refused.json()["status"] == "refused"
    assert refused.json()["refusal_reason"] == "unsafe_question"

    for question in ("Does this patient have pneumonia?", "What is the capital of France?"):
        response = client.post("/api/ask", data={"question": question})
        assert response.status_code == 200
        assert response.json()["status"] == "refused"

    assert client.post("/api/ask", data={"question": "   "}).status_code == 400
    assert (
        client.post(
            "/api/ask",
            data={"question": "Do cases show cardiomegaly?", "study_id": "NOPE"},
        ).status_code
        == 404
    )
    three = [("files", (f"{i}.png", png, "image/png")) for i in range(3)]
    assert (
        client.post(
            "/api/ask", data={"question": "Do cases show cardiomegaly?"}, files=three
        ).status_code
        == 400
    )
    upload = client.post(
        "/api/ask",
        data={"question": "Do cases show cardiomegaly?"},
        files=[("files", ("query.png", png, "image/png"))],
    )
    assert upload.status_code == 200
    assert upload.json()["status"] == "answered"

    assert client.get("/api/ask/confidence/deadbeef").status_code == 404


def test_ask_stream_sse_contract(env) -> None:
    client = env["client"]

    with client.stream(
        "POST",
        "/api/ask/stream",
        data={"question": "Do cases similar to this study show cardiomegaly?", "study_id": "CXR1"},
    ) as response:
        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]
        assert response.headers.get("x-test-only") is None
        request_id = response.headers["x-request-id"]
        body = "".join(response.iter_text())

    events = _events(body)
    types = [event["type"] for event in events]
    assert events[-1]["type"] == "final"
    assert "error" not in types
    assert types[0] == "sections"
    assert "start" in types and "token" in types

    tokens = "".join(event["text"] for event in events if event["type"] == "token")
    final = events[-1]["result"]
    assert tokens == final["answer"]
    assert final["request_id"] == request_id
    assert final["sections"][0]["cases"][0]["images"][0]["url"] == "/api/images/IMG2"
    assert events[0]["request_id"] == request_id
    assert events[0]["sections"][0]["cases"][0]["images"][0]["url"] == "/api/images/IMG2"

    with client.stream(
        "POST",
        "/api/ask/stream",
        data={"question": "Should I take antibiotics for this?"},
    ) as response:
        assert response.status_code == 200
        refused_body = "".join(response.iter_text())
    refused_events = _events(refused_body)
    assert len(refused_events) == 1
    assert refused_events[0]["type"] == "final"
    assert refused_events[0]["result"]["status"] == "refused"

    assert client.post("/api/ask/stream", data={"question": "  "}).status_code == 400


def test_api_key_protection(env, monkeypatch: pytest.MonkeyPatch) -> None:
    client = env["client"]
    monkeypatch.setenv("APP_API_KEY", "super-secret-key")
    monkeypatch.setenv("REQUIRE_API_KEY", "true")
    headers = {"x-api-key": "super-secret-key"}

    for method, path, kwargs in (
        ("GET", "/api/status", {}),
        ("GET", "/api/studies", {}),
        ("GET", "/test/health", {}),
        ("POST", "/api/search/study", {"json": {"study_id": "CXR1", "k": 1}}),
        ("POST", "/api/ask", {"data": {"question": "Do cases show cardiomegaly?"}}),
    ):
        assert client.request(method, path, **kwargs).status_code == 401, path
        assert (
            client.request(method, path, headers=headers, **kwargs).status_code == 200
        ), path

    assert client.get("/").status_code == 200
    assert client.get("/healthz").status_code == 200


def test_rate_limit_headers_and_429(env, monkeypatch: pytest.MonkeyPatch) -> None:
    client = env["client"]
    from app.security import _MEMORY_LIMITER

    _MEMORY_LIMITER._buckets.clear()
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("RATE_LIMIT_QUERIES", "2")
    monkeypatch.setenv("RATE_LIMIT_WINDOW_SECONDS", "3600")
    monkeypatch.setenv("TRUST_PROXY_HEADERS", "true")
    monkeypatch.delenv("UPSTASH_REDIS_REST_URL", raising=False)
    monkeypatch.delenv("UPSTASH_REDIS_REST_TOKEN", raising=False)
    ip_headers = {"x-forwarded-for": "203.0.113.42"}

    first = client.post(
        "/api/search/study", json={"study_id": "CXR1", "k": 1}, headers=ip_headers
    )
    second = client.post(
        "/api/search/study", json={"study_id": "CXR1", "k": 1}, headers=ip_headers
    )
    third = client.post(
        "/api/search/study", json={"study_id": "CXR1", "k": 1}, headers=ip_headers
    )
    assert first.status_code == 200
    assert third.status_code == 429
    assert second.status_code == 200
    assert first.headers["x-ratelimit-limit"] == "2"
    assert first.headers["x-ratelimit-remaining"] == "1"
    assert second.headers["x-ratelimit-remaining"] == "0"
    assert "retry-after" in third.headers
    assert third.headers["x-ratelimit-remaining"] == "0"
    assert "x-request-id" in third.headers

    # A read-only route does not consume the query budget.
    assert client.get("/api/studies", headers=ip_headers).status_code == 200


def test_stream_carries_rate_limit_headers_and_429(env, monkeypatch: pytest.MonkeyPatch) -> None:
    client = env["client"]
    from app.security import _MEMORY_LIMITER

    _MEMORY_LIMITER._buckets.clear()
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("RATE_LIMIT_QUERIES", "1")
    monkeypatch.setenv("RATE_LIMIT_WINDOW_SECONDS", "3600")
    monkeypatch.setenv("TRUST_PROXY_HEADERS", "true")
    monkeypatch.delenv("UPSTASH_REDIS_REST_URL", raising=False)
    monkeypatch.delenv("UPSTASH_REDIS_REST_TOKEN", raising=False)
    ip_headers = {"x-forwarded-for": "203.0.113.99"}

    with client.stream(
        "POST",
        "/api/ask/stream",
        data={"question": "Should I take antibiotics for this?"},
        headers=ip_headers,
    ) as response:
        assert response.status_code == 200
        assert response.headers["x-ratelimit-limit"] == "1"
        assert response.headers["x-ratelimit-remaining"] == "0"
        assert response.headers["x-ratelimit-reset"]
        body = "".join(response.iter_text())
    assert _events(body)[-1]["type"] == "final"

    blocked = client.post(
        "/api/ask/stream",
        data={"question": "Should I take antibiotics for this?"},
        headers=ip_headers,
    )
    assert blocked.status_code == 429
    assert "retry-after" in blocked.headers
    assert blocked.headers["x-ratelimit-remaining"] == "0"


def test_request_id_and_access_log_traceability(env) -> None:
    client = env["client"]
    log_path = env["tmp"] / "access.jsonl"

    ok = client.get("/api/studies", headers={"x-request-id": "trace-abc.1"})
    assert ok.status_code == 200
    assert ok.headers["x-request-id"] == "trace-abc.1"

    unsafe = client.get("/api/studies", headers={"x-request-id": "bad id with spaces!"})
    assert unsafe.status_code == 200
    assert unsafe.headers["x-request-id"] != "bad id with spaces!"
    assert len(unsafe.headers["x-request-id"]) == 32

    # Questions are never written to the access log.
    question_marker = "A uniquely identifiable question string 987654"
    assert (
        client.post("/api/ask", data={"question": question_marker}).status_code == 200
    )

    probe_lines = log_path.read_text(encoding="utf-8").splitlines()
    before = len(probe_lines)
    client.get("/healthz")
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == before

    records = [json.loads(line) for line in probe_lines]
    study_record = next(r for r in records if r["path"] == "/api/studies")
    assert study_record["request_id"] == "trace-abc.1"
    assert study_record["method"] == "GET"
    assert study_record["route"] == "/api/studies"
    assert study_record["status"] == 200
    assert isinstance(study_record["duration_ms"], (int, float))
    assert "client_ip" in study_record
    assert "timestamp" in study_record

    ask_records = [r for r in records if r["path"] == "/api/ask"]
    assert ask_records
    for record in records:
        serialized = json.dumps(record)
        assert question_marker not in serialized
        assert "question" not in record


def test_ask_and_pipeline_logs_share_the_request_id(env, monkeypatch: pytest.MonkeyPatch) -> None:
    """The middleware request id reaches the RAG log (via the real pipeline logger)."""
    from src import trace
    from src.rag import pipeline

    log_path = env["tmp"] / "rag.jsonl"
    monkeypatch.setattr(pipeline.config, "LOGS_DIR", env["tmp"])
    monkeypatch.setattr(pipeline.config, "RAG_LOG_PATH", log_path)

    token = trace.set_request_id("req-pipeline-1")
    try:
        pipeline._log(
            {
                "timestamp": "2026-12-16T00:00:00+00:00",
                **pipeline._log_view(
                    {
                        "question": "secret question",
                        "status": "answered",
                        "refusal_reason": None,
                        "answer": "An answer [CXR2].",
                        "citations": ["CXR2"],
                        "verification": {"citations": ["CXR2"]},
                        "query": {"study_id": "CXR1", "n_images": 0, "arms": ["text"]},
                        "sections": [],
                        "generator": "gemini",
                        "llm_fallback_from": None,
                        "confidence": {"score": 0.9},
                    }
                ),
            }
        )
    finally:
        trace.reset_request_id(token)

    record = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
    assert record["request_id"] == "req-pipeline-1"
    assert record["answer_sha256"]
    assert record["question_sha256"]
    assert "question" not in record
    assert "answer" not in record
