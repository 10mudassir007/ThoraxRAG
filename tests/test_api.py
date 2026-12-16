"""API-surface tests: route table, classification, and shared validation.

These only need the route table and pure helpers, so they run without the
dataset, Qdrant or the models.  They are skipped when the optional ``demo``
dependency group (FastAPI) is not installed.
"""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")

from fastapi import HTTPException, Response  # noqa: E402

from app.main import (  # noqa: E402
    TEST_ONLY_PATHS,
    _validate_ask_inputs,
    app,
)


def _routes() -> set[tuple[str, str]]:
    routes: set[tuple[str, str]] = set()
    for route in app.routes:
        for method in getattr(route, "methods", None) or set():
            routes.add((method, getattr(route, "path", "")))
    return routes


def test_retrieval_api_is_not_under_the_test_prefix() -> None:
    routes = _routes()
    assert ("GET", "/") in routes
    assert ("GET", "/api/status") in routes
    assert ("GET", "/test/") in routes
    assert ("GET", "/api/studies") in routes
    assert ("GET", "/api/studies/{study_id}") in routes
    assert ("POST", "/api/search/study") in routes
    assert ("POST", "/api/search/images") in routes
    assert ("GET", "/api/images/{image_id}") in routes
    assert ("POST", "/api/ask") in routes
    assert ("POST", "/api/ask/stream") in routes
    assert ("GET", "/api/ask/confidence/{job_id}") in routes


def test_only_the_demo_page_and_health_are_test_only() -> None:
    assert TEST_ONLY_PATHS == frozenset({"/test", "/test/", "/test/health"})
    assert all(not path.startswith("/api") for path in TEST_ONLY_PATHS)


def test_app_is_not_described_as_test_only() -> None:
    assert "test only" not in (app.description or "").lower()
    assert "test api" not in (app.title or "").lower()


def test_empty_question_is_rejected_before_any_corpus_lookup() -> None:
    with pytest.raises(HTTPException) as excinfo:
        _validate_ask_inputs("   ", None, None)
    assert excinfo.value.status_code == 400


def test_too_many_uploads_are_rejected() -> None:
    with pytest.raises(HTTPException) as excinfo:
        _validate_ask_inputs("question", None, [object(), object(), object()])
    assert excinfo.value.status_code == 400


def test_api_key_verification_enforced_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    from starlette.requests import Request

    from app.security import verify_api_key

    monkeypatch.setenv("APP_API_KEY", "super-secret-key")
    monkeypatch.setenv("REQUIRE_API_KEY", "true")

    def make_req(headers: list[tuple[bytes, bytes]]) -> Request:
        return Request({"type": "http", "headers": headers})

    with pytest.raises(HTTPException) as missing_exc:
        verify_api_key(make_req([]))
    assert missing_exc.value.status_code == 401

    with pytest.raises(HTTPException) as wrong_exc:
        verify_api_key(make_req([(b"x-api-key", b"wrong-key")]))
    assert wrong_exc.value.status_code == 401

    verify_api_key(make_req([(b"x-api-key", b"super-secret-key")]))


def test_rate_limiter_blocks_after_five_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    from starlette.requests import Request

    from app.security import _MEMORY_LIMITER, enforce_query_rate_limit

    monkeypatch.setenv("RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("RATE_LIMIT_QUERIES", "5")
    monkeypatch.setenv("RATE_LIMIT_WINDOW_SECONDS", "3600")
    monkeypatch.setenv("TRUST_PROXY_HEADERS", "true")
    monkeypatch.delenv("UPSTASH_REDIS_REST_URL", raising=False)
    monkeypatch.delenv("UPSTASH_REDIS_REST_TOKEN", raising=False)

    _MEMORY_LIMITER._buckets.clear()

    req = Request(
        {
            "type": "http",
            "headers": [(b"x-forwarded-for", b"203.0.113.42")],
            "client": ("127.0.0.1", 12345),
        }
    )

    for index in range(5):
        response = Response()
        enforce_query_rate_limit(req, response)
        assert response.headers["X-RateLimit-Limit"] == "5"
        assert response.headers["X-RateLimit-Remaining"] == str(4 - index)

    with pytest.raises(HTTPException) as excinfo:
        enforce_query_rate_limit(req, Response())
    assert excinfo.value.status_code == 429
    assert excinfo.value.headers is not None
    assert "Retry-After" in excinfo.value.headers


def test_healthz_route_exists() -> None:
    assert ("GET", "/healthz") in _routes()


def test_product_ui_and_test_diagnostics_are_separate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.testclient import TestClient

    monkeypatch.setenv("ENABLE_TEST_UI", "true")
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "text/html" in home.headers["content-type"]
    assert "ThoraxRAG" in home.text
    assert home.headers.get("x-test-only") is None
    assert "X-Request-ID" in home.headers

    test_page = client.get("/test/")
    assert test_page.status_code == 200
    assert test_page.headers.get("x-test-only") == "true"
    assert "test-only" in test_page.text.lower()


def test_disabling_test_ui_keeps_product_ui(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.testclient import TestClient

    monkeypatch.setenv("ENABLE_TEST_UI", "false")
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/test").status_code == 404
    assert client.get("/test/").status_code == 404
    assert client.get("/test/health").status_code == 404
