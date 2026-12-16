"""In-process background jobs for deferred confidence scoring.

The answer path must not wait for the RAGAS judge, so the judge runs on a
daemon thread and the API polls for the result.  Jobs live in memory only: a
multi-worker deployment needs a shared store instead.

The pool is bounded: at most ``RAG_CONFIDENCE_MAX_WORKERS`` judges run at once
and at most ``RAG_CONFIDENCE_MAX_JOBS`` are tracked, so a request flood cannot
spawn unbounded threads or retain unbounded retrieved evidence.  When the pool is
saturated ``submit`` returns ``None`` and the caller falls back to the fast
heuristic instead of queueing.

The worker touches no heavyweight imports itself; the submitted callable is
responsible for importing RAGAS only when it actually runs.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable

from src.rag import config

_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, object]] = {}
_STATUSES = ("pending", "done", "error")
_WORKERS: threading.BoundedSemaphore | None = None


def _workers() -> threading.BoundedSemaphore:
    global _WORKERS
    if _WORKERS is None:
        _WORKERS = threading.BoundedSemaphore(config.RAG_CONFIDENCE_MAX_WORKERS)
    return _WORKERS


def submit(fn: Callable[[str], dict[str, object] | None]) -> str | None:
    """Run ``fn(job_id)`` on a daemon thread, or return ``None`` when saturated."""
    semaphore = _workers()
    with _LOCK:
        _prune_locked()
        if len(_JOBS) >= config.RAG_CONFIDENCE_MAX_JOBS:
            return None
    # Refuse (caller falls back to the heuristic) rather than queue unbounded work.
    if not semaphore.acquire(blocking=False):
        return None

    job_id = uuid.uuid4().hex[:12]
    with _LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "status": "pending",
            "confidence": None,
            "error": None,
            "created": time.monotonic(),
            "finished": None,
        }
    try:
        threading.Thread(
            target=_run,
            args=(job_id, fn),
            name=f"confidence-{job_id}",
            daemon=True,
        ).start()
    except RuntimeError:  # pragma: no cover - thread creation failure
        semaphore.release()
        with _LOCK:
            _JOBS.pop(job_id, None)
        return None
    return job_id


def _run(job_id: str, fn: Callable[[str], dict[str, object] | None]) -> None:
    try:
        confidence = fn(job_id)
        status, error = "done", None
    except Exception as exc:  # noqa: BLE001 - the job must record any failure
        confidence, status, error = None, "error", str(exc)
    finally:
        _workers().release()

    with _LOCK:
        job = _JOBS.get(job_id)
        if job is None:  # expired while running
            return
        job.update(
            status=status,
            confidence=confidence,
            error=error,
            finished=time.monotonic(),
        )


def get(job_id: str) -> dict[str, object] | None:
    """A job snapshot, or None when unknown/expired."""
    with _LOCK:
        _prune_locked()
        job = _JOBS.get(job_id)
        if job is None:
            return None
        return {
            "job_id": job["job_id"],
            "status": job["status"],
            "confidence": job["confidence"],
            "error": job["error"],
        }


def status() -> dict[str, object]:
    """Counts and limits for the health endpoint."""
    with _LOCK:
        _prune_locked()
        counts = {name: 0 for name in _STATUSES}
        for job in _JOBS.values():
            state = str(job["status"])
            counts[state] = counts.get(state, 0) + 1
    return {
        **counts,
        "total": sum(counts.values()),
        "ttl_seconds": config.RAG_CONFIDENCE_JOB_TTL_SECONDS,
        "max_workers": config.RAG_CONFIDENCE_MAX_WORKERS,
        "max_jobs": config.RAG_CONFIDENCE_MAX_JOBS,
    }


def _prune_locked() -> None:
    cutoff = time.monotonic() - config.RAG_CONFIDENCE_JOB_TTL_SECONDS
    expired = [
        job_id
        for job_id, job in _JOBS.items()
        if float(job["created"]) < cutoff
    ]
    for job_id in expired:
        _JOBS.pop(job_id, None)
