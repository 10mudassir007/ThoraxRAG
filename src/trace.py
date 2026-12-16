"""Request-scoped identifiers shared by the API and the RAG pipeline.

The HTTP layer sets a request id per request; anything that writes a log record
(access log, ``logs/rag.jsonl``) can read it via :func:`current_request_id` so
all records for one request can be correlated without a database.
"""

from __future__ import annotations

import contextvars
import re
import uuid

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id", default="-"
)

# Only short, safe identifiers are accepted from an upstream proxy; anything
# else is replaced with a freshly generated id so callers cannot inject log
# fields or unbounded strings.
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def new_request_id() -> str:
    """Return a fresh 32-character hex request identifier."""
    return uuid.uuid4().hex


def resolve_request_id(incoming: str | None) -> str:
    """Keep a valid upstream request id, otherwise generate a new one."""
    if incoming:
        candidate = incoming.strip()
        if _REQUEST_ID_RE.match(candidate):
            return candidate
    return new_request_id()


def current_request_id() -> str:
    """Return the request id bound to the current execution context."""
    return request_id_var.get()


def set_request_id(request_id: str) -> contextvars.Token[str]:
    """Bind ``request_id`` to the current context; pass the token to reset."""
    return request_id_var.set(request_id)


def reset_request_id(token: contextvars.Token[str]) -> None:
    """Restore the previous request id from ``token``."""
    request_id_var.reset(token)
