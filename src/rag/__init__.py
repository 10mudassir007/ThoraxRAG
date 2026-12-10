"""Grounded question answering over retrieved IU X-Ray cases.

The package is deliberately small and split by responsibility:

- ``config``     environment, paths and guardrail constants
- ``corpus``     study metadata, labels, report text and image paths
- ``centering``  the saved report-v1 centering mean (load, never recompute)
- ``retrieval``  image arm (proj-v1) and text arm (report-v1)
- ``stats``      per-section label counts and corpus base rates
- ``context``    the only text the generator is allowed to see
- ``generate``   Gemini call (model name from ``GEMINI_MODEL``)
- ``verify``     citation and numeric-claim verification
- ``pipeline``   ``ask()``: refusal, retrieval, generation, logging

The public entry point is :func:`src.rag.pipeline.ask`.
"""

__all__ = ["ask"]


def __getattr__(name: str):
    """Lazily expose ``ask`` without importing the pipeline at package import."""
    if name == "ask":
        from src.rag.pipeline import ask

        return ask
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")