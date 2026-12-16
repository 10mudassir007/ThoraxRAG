"""LangChain embeddings backed by the project's BiomedCLIP text tower.

RAGAS' answer-relevancy metric needs embeddings; reusing the text tower avoids
downloading a second sentence-transformer and keeps the score in the same space
as the retrieval text arm.

This module requires the optional ``ragas`` extra (``langchain-core``) and is
imported lazily by the RAGAS confidence path, so the default pipeline never needs
it installed.
"""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.embeddings import Embeddings

from src.rag.retrieval import load_text_encoder


class BiomedClipEmbeddings(Embeddings):
    """512-d BiomedCLIP text embeddings for RAGAS."""

    def __init__(self) -> None:
        self._encoder = load_text_encoder()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encoder(list(texts)).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self._encoder([text])[0].tolist()