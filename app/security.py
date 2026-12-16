"""Security helpers for ThoraxRAG: API key verification and per-IP rate limiting.

Designed for two-tier deployment:
- Browser -> Vercel (static UI + serverless BFF proxy, no secrets in browser)
- Vercel BFF -> FastAPI Cloud (authenticated with ``X-API-Key``)

When ``APP_API_KEY`` is set, all protected routes require a matching
``X-API-Key`` header.  Expensive retrieval/QA routes are additionally
rate-limited per client IP (default: 5 queries per 24 hours), backed by
Upstash Redis REST when configured or an in-memory store otherwise.

This is a demo identity model, not a user system: there are no accounts, no
login, and no per-user quota.  The browser never sees the shared key; the BFF
proxy (``api/proxy.js``) injects it server-side and forwards the client IP.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from fastapi import HTTPException, Request, Response

logger = logging.getLogger("thoraxrag.security")

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in _TRUE_VALUES


def env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        logger.warning("Invalid integer for %s=%r; using %d", name, raw, default)
        return default


def get_cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "")
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def validate_security_startup() -> None:
    """Fail fast if production mode requires an API key that was not configured."""
    if env_flag("REQUIRE_API_KEY", default=False) and not os.getenv("APP_API_KEY", "").strip():
        raise RuntimeError(
            "REQUIRE_API_KEY is enabled but APP_API_KEY is empty. "
            "Set APP_API_KEY before starting the server."
        )


def verify_api_key(request: Request) -> None:
    """Enforce ``X-API-Key`` when ``APP_API_KEY`` is configured."""
    expected = os.getenv("APP_API_KEY", "").strip()
    if not expected:
        if env_flag("REQUIRE_API_KEY", default=False):
            raise HTTPException(status_code=500, detail="Server API key is not configured.")
        return

    provided = request.headers.get("x-api-key", "").strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )


def extract_client_ip(request: Request) -> str:
    """Return the client IP, honoring proxy headers only when explicitly trusted."""
    if env_flag("TRUST_PROXY_HEADERS", default=False):
        vercel_ip = request.headers.get("x-vercel-forwarded-for", "").strip()
        if vercel_ip:
            return vercel_ip.split(",")[0].strip()
        forwarded_for = request.headers.get("x-forwarded-for", "").strip()
        if forwarded_for:
            return forwarded_for.split(",")[0].strip()
        real_ip = request.headers.get("x-real-ip", "").strip()
        if real_ip:
            return real_ip
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    reset_after: int


class InMemoryRateLimiter:
    """Thread-safe fixed-window per-IP rate limiter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[int, float]] = {}

    def check(self, key: str, limit: int, window_seconds: int) -> RateLimitResult:
        now = time.time()
        with self._lock:
            count, expires_at = self._buckets.get(key, (0, now + window_seconds))
            if now >= expires_at:
                count = 0
                expires_at = now + window_seconds

            if count >= limit:
                reset_after = max(1, int(expires_at - now))
                return RateLimitResult(
                    allowed=False,
                    limit=limit,
                    remaining=0,
                    reset_after=reset_after,
                )

            count += 1
            self._buckets[key] = (count, expires_at)
            # Prune expired entries opportunistically to keep memory bounded.
            if len(self._buckets) > 4096:
                expired = [k for k, (_, exp) in self._buckets.items() if now >= exp]
                for k in expired:
                    del self._buckets[k]

            reset_after = max(1, int(expires_at - now))
            return RateLimitResult(
                allowed=True,
                limit=limit,
                remaining=max(0, limit - count),
                reset_after=reset_after,
            )


class UpstashRateLimiter:
    """Fixed-window per-IP rate limiter backed by Upstash Redis REST API."""

    def __init__(self, rest_url: str, rest_token: str) -> None:
        if not rest_url.startswith("https://"):
            raise ValueError("UPSTASH_REDIS_REST_URL must use https://")
        self._rest_url = rest_url.rstrip("/")
        self._rest_token = rest_token

    def check(self, key: str, limit: int, window_seconds: int) -> RateLimitResult:
        pipeline = [
            ["INCR", key],
            ["TTL", key],
        ]
        payload = json.dumps(pipeline).encode("utf-8")
        req = urllib.request.Request(  # noqa: S310 - self._rest_url is https-validated
            f"{self._rest_url}/pipeline",
            data=payload,
            method="POST",
            headers={
                "Authorization": f"Bearer {self._rest_token}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=3.0) as resp:  # noqa: S310 - https validated
            body = json.loads(resp.read().decode("utf-8"))

        count = int(body[0]["result"])
        ttl = int(body[1]["result"])
        if ttl < 0:
            expire_req = urllib.request.Request(  # noqa: S310 - https validated
                f"{self._rest_url}/expire/{urllib.parse.quote(key, safe='')}/{window_seconds}",
                method="POST",
                headers={"Authorization": f"Bearer {self._rest_token}"},
            )
            with urllib.request.urlopen(expire_req, timeout=3.0):  # noqa: S310 - https validated
                pass
            ttl = window_seconds

        allowed = count <= limit
        return RateLimitResult(
            allowed=allowed,
            limit=limit,
            remaining=max(0, limit - count),
            reset_after=max(1, ttl),
        )


_MEMORY_LIMITER = InMemoryRateLimiter()


def enforce_query_rate_limit(request: Request, response: Response) -> None:
    """Enforce per-IP query limits on expensive retrieval and QA endpoints.

    Allowed requests carry ``X-RateLimit-Limit/Remaining/Reset`` headers so the
    client can show how much of the demo quota is left; a blocked request
    raises 429 with ``Retry-After``.
    """
    if not env_flag("RATE_LIMIT_ENABLED", default=True):
        return

    limit = env_int("RATE_LIMIT_QUERIES", default=5, minimum=1)
    window_seconds = env_int("RATE_LIMIT_WINDOW_SECONDS", default=86400, minimum=1)
    ip = extract_client_ip(request)
    bucket_key = f"thoraxrag:rl:{ip}"

    rest_url = os.getenv("UPSTASH_REDIS_REST_URL", "").strip()
    rest_token = os.getenv("UPSTASH_REDIS_REST_TOKEN", "").strip()

    result: RateLimitResult
    if rest_url and rest_token:
        try:
            limiter = UpstashRateLimiter(rest_url, rest_token)
            result = limiter.check(bucket_key, limit, window_seconds)
        except (OSError, ValueError, urllib.error.URLError, KeyError, TypeError) as exc:
            logger.warning("Upstash rate limit failed (%s); falling back to memory", exc)
            result = _MEMORY_LIMITER.check(bucket_key, limit, window_seconds)
    else:
        result = _MEMORY_LIMITER.check(bucket_key, limit, window_seconds)

    if not result.allowed:
        raise HTTPException(
            status_code=429,
            detail=(
                f"Demo rate limit reached ({result.limit} queries per "
                f"{window_seconds}s). Please try again later."
            ),
            headers={
                "Retry-After": str(result.reset_after),
                "X-RateLimit-Limit": str(result.limit),
                "X-RateLimit-Remaining": "0",
                "X-RateLimit-Reset": str(result.reset_after),
            },
        )
    response.headers["X-RateLimit-Limit"] = str(result.limit)
    response.headers["X-RateLimit-Remaining"] = str(result.remaining)
    response.headers["X-RateLimit-Reset"] = str(result.reset_after)
