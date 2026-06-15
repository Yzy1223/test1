from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import httpx

from serve.retrieval import Candidate


class Reranker(Protocol):
    name: str

    async def rerank(self, query: str, candidates: list[Candidate], top_n: int) -> list[Candidate]:
        """Return candidates sorted by relevance to the query."""
        ...


@dataclass
class NoopReranker:
    name: str = "noop"

    async def rerank(self, query: str, candidates: list[Candidate], top_n: int) -> list[Candidate]:
        """Return the existing candidate order when no external reranker is configured."""
        return candidates[:top_n]


@dataclass
class QwenReranker:
    api_key: str
    model: str = "qwen3-rerank"
    url: str = "https://dashscope.aliyuncs.com/compatible-api/v1/reranks"
    timeout_seconds: float = 20.0

    @property
    def name(self) -> str:
        """Expose the configured Qwen rerank model name for API responses."""
        return self.model

    async def rerank(self, query: str, candidates: list[Candidate], top_n: int) -> list[Candidate]:
        """Call DashScope's Qwen reranker and map scores back onto local candidates."""
        if not candidates:
            return []

        payload = {
            "model": self.model,
            "query": query,
            "documents": [candidate.text for candidate in candidates],
            "top_n": min(top_n, len(candidates)),
            "return_documents": False,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            response = await client.post(self.url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()

        reranked: list[Candidate] = []
        for item in data.get("results", []):
            index = item.get("index")
            if not isinstance(index, int) or index < 0 or index >= len(candidates):
                continue
            candidate = candidates[index].copy()
            score = float(item.get("relevance_score", candidate.score))
            candidate.score = score
            candidate.route_scores["qwen_rerank"] = score
            reranked.append(candidate)

        return reranked[:top_n] if reranked else candidates[:top_n]
