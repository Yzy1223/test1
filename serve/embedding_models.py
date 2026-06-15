from __future__ import annotations

from typing import Protocol

from langchain_community.embeddings import DashScopeEmbeddings

from serve.config import Settings
from serve.retrieval import hashed_embedding


class EmbeddingModel(Protocol):
    """Small protocol shared by DashScope and local fallback embeddings."""

    name: str

    def embed_query(self, text: str) -> list[float]:
        """Embed one query string."""
        ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document strings."""
        ...


class LocalHashEmbeddings:
    """Fallback embedding adapter used only when no DashScope key is configured."""

    name = "local-hash"

    def embed_query(self, text: str) -> list[float]:
        """Embed one query with the deterministic local hash vectorizer."""
        return hashed_embedding(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document texts with the deterministic local hash vectorizer."""
        return [hashed_embedding(text) for text in texts]


def build_embedding_model(settings: Settings) -> EmbeddingModel:
    """Create the configured embedding model for indexing and retrieval."""
    if not settings.dashscope_api_key:
        return LocalHashEmbeddings()
    return DashScopeEmbeddings(
        model=settings.qwen_embedding_model,
        dashscope_api_key=settings.dashscope_api_key,
    )
