"""Structured access logging for traceable requests.

Every request gets an ``X-Request-ID`` response header (an incoming header is
reused only if it is a short safe token).  Each non-probe request appends one
JSON line to ``logs/access.jsonl`` (``ACCESS_LOG_PATH`` overrides the path,
``ACCESS_LOG_ENABLED=false`` disables the file).  The same request id is written
to ``logs/rag.jsonl`` by the RAG pipeline, so an answer can be traced from the
response header to both logs without a database.

Access log records never include query text, question text, answer text or
request bodies.  Only method, path, route template, status, duration, client IP
and the error type (if the request raised) are recorded.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger("thoraxrag.access")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ACCESS_LOG_PATH = PROJECT_ROOT / "logs" / "access.jsonl"

# Liveness probes would otherwise dominate the access log.
SKIP_ACCESS_LOG_PATHS = frozenset({"/healthz"})

_ACCESS_LOCK = threading.Lock()


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def access_log_enabled() -> bool:
    """Whether access records are appended to disk (default: true)."""
    return _env_flag("ACCESS_LOG_ENABLED", default=True)


def access_log_path() -> Path:
    """Resolve the access-log file; relative values are rooted at the repo."""
    raw = os.getenv("ACCESS_LOG_PATH", "").strip()
    if not raw:
        return DEFAULT_ACCESS_LOG_PATH
    path = Path(raw)
    return path if path.is_absolute() else PROJECT_ROOT / path


def write_access_record(record: dict[str, object]) -> None:
    """Emit one access record to the logger and the JSONL file (best effort)."""
    line = json.dumps(record, ensure_ascii=False)
    logger.info(line)
    if not access_log_enabled():
        return
    try:
        path = access_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with _ACCESS_LOCK:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
    except OSError:
        # Logging must never break a response.
        pass


def utc_timestamp() -> str:
    """Current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()
