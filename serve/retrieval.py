from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import blake2b
from pathlib import Path

from langchain_community.embeddings import DashScopeEmbeddings

from serve.config import Settings


TOKEN_RE = re.compile("[A-Za-z0-9_%.-]+|[\u4e00-\u9fff]")
VECTOR_DIM = 512
COMMODITY_CHARS = set("锂铜锌镍钴金银铀煤铁铝锡铅")


@dataclass
class Candidate:
    chunk_id: str
    document_id: str
    text: str
    score: float
    title: str | None = None
    url: str | None = None
    source: str | None = None
    published_at: str | None = None
    route_scores: dict[str, float] = field(default_factory=dict)

    def copy(self) -> "Candidate":
        """Create a detached copy so rerankers can mutate scores safely."""
        return Candidate(
            chunk_id=self.chunk_id,
            document_id=self.document_id,
            text=self.text,
            score=self.score,
            title=self.title,
            url=self.url,
            source=self.source,
            published_at=self.published_at,
            route_scores=dict(self.route_scores),
        )


def tokenize(text: str) -> list[str]:
    """Tokenize mixed Chinese/English text for lexical recall and local vectors."""
    tokens: list[str] = []
    chinese_chars: list[str] = []
    for match in TOKEN_RE.finditer(text):
        token = match.group(0).lower()
        if "\u4e00" <= token <= "\u9fff":
            chinese_chars.append(token)
        else:
            tokens.append(token)

    joined_chinese = "".join(chinese_chars)
    bigrams = [joined_chinese[index : index + 2] for index in range(max(0, len(joined_chinese) - 1))]
    commodities = [token for token in chinese_chars if token in COMMODITY_CHARS]
    return tokens + commodities + bigrams


def hashed_embedding(text: str, dim: int = VECTOR_DIM) -> list[float]:
    """Build a deterministic lightweight embedding for offline development."""
    vector = [0.0] * dim
    for token in tokenize(text):
        digest = blake2b(token.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[bucket] += sign

    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def cosine(left: list[float], right: list[float]) -> float:
    """Compute cosine similarity for already-normalized vectors."""
    return sum(a * b for a, b in zip(left, right))


def parse_datetime(value: str | None) -> datetime | None:
    """Parse ISO timestamps while tolerating missing or malformed values."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


class MultiRouteRetriever:
    def __init__(self, db_path: str, per_route: int = 30, settings: Settings | None = None) -> None:
        """Configure the local SQLite-backed retriever."""
        self.db_path = Path(db_path)
        self.per_route = per_route
        self.settings = settings

    def retrieve(self, query: str, limit: int = 50) -> list[Candidate]:
        """Run all recall routes and fuse their rankings into one candidate list."""
        rows = self._load_chunks()
        route_rankings = {
            "lexical": self._lexical_recall(query, rows),
            "dense": self._dense_recall(query, rows),
            "recency": self._recency_recall(query, rows),
        }
        return self._rrf_fuse(route_rankings, limit=limit)

    def _connect(self) -> sqlite3.Connection:
        """Open the retrieval database and return rows addressable by column name."""
        if not self.db_path.exists():
            raise FileNotFoundError(f"RAG database not found: {self.db_path}")
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _load_chunks(self) -> list[sqlite3.Row]:
        """Load all indexed chunks for the current in-memory scoring pass."""
        with self._connect() as conn:
            return list(
                conn.execute(
                    """
                    SELECT chunk_id, document_id, title, url, source, published_at, text, vector_json
                    FROM chunks
                    """
                )
            )

    def _lexical_recall(self, query: str, rows: list[sqlite3.Row]) -> list[Candidate]:
        """Score chunks by token overlap, with a title boost for exact topic matches."""
        query_tokens = set(tokenize(query))
        scored: list[Candidate] = []
        for row in rows:
            text_tokens = tokenize(self._searchable_text(row))
            if not text_tokens:
                continue
            overlap = sum(1 for token in text_tokens if token in query_tokens)
            if overlap == 0:
                continue
            title_tokens = set(tokenize(row["title"] or ""))
            title_boost = 1.5 * len(query_tokens & title_tokens)
            score = (overlap + title_boost) / math.sqrt(len(text_tokens))
            scored.append(self._candidate_from_row(row, score, "lexical"))
        return sorted(scored, key=lambda item: item.score, reverse=True)[: self.per_route]

    def _dense_recall(self, query: str, rows: list[sqlite3.Row]) -> list[Candidate]:
        """Score chunks by embedding cosine similarity."""
        query_vector = self._embed_query(query)
        scored: list[Candidate] = []
        for row in rows:
            vector = json.loads(row["vector_json"])
            if len(vector) != len(query_vector):
                continue
            score = cosine(query_vector, vector)
            if score > 0:
                scored.append(self._candidate_from_row(row, score, "dense"))
        return sorted(scored, key=lambda item: item.score, reverse=True)[: self.per_route]

    def _recency_recall(self, query: str, rows: list[sqlite3.Row]) -> list[Candidate]:
        """Favor recent chunks that still overlap with the query topic."""
        query_tokens = set(tokenize(query))
        now = datetime.now(timezone.utc)
        scored: list[Candidate] = []
        for row in rows:
            published_at = parse_datetime(row["published_at"])
            if not published_at:
                continue
            if published_at.tzinfo is None:
                published_at = published_at.replace(tzinfo=timezone.utc)
            age_days = max(0.0, (now - published_at).total_seconds() / 86400)
            freshness = math.exp(-age_days / 14.0)
            text_tokens = set(tokenize(self._searchable_text(row)))
            topicality = len(query_tokens & text_tokens) / max(1, len(query_tokens))
            if topicality < 0.08:
                continue
            score = freshness * (0.2 + topicality)
            scored.append(self._candidate_from_row(row, score, "recency"))
        return sorted(scored, key=lambda item: item.score, reverse=True)[: self.per_route]

    def _rrf_fuse(self, route_rankings: dict[str, list[Candidate]], limit: int) -> list[Candidate]:
        """Merge recall rankings with reciprocal rank fusion."""
        fused: dict[str, Candidate] = {}
        scores: defaultdict[str, float] = defaultdict(float)
        k = 60

        for route, ranking in route_rankings.items():
            for rank, candidate in enumerate(ranking, start=1):
                if candidate.chunk_id not in fused:
                    fused[candidate.chunk_id] = candidate.copy()
                    fused[candidate.chunk_id].score = 0.0
                    fused[candidate.chunk_id].route_scores = {}
                route_score = candidate.route_scores.get(route, candidate.score)
                fused[candidate.chunk_id].route_scores[route] = route_score
                scores[candidate.chunk_id] += 1.0 / (k + rank)

        for chunk_id, score in scores.items():
            fused[chunk_id].score = score

        return sorted(fused.values(), key=lambda item: item.score, reverse=True)[:limit]

    def _candidate_from_row(self, row: sqlite3.Row, score: float, route: str) -> Candidate:
        """Convert a database row and route score into a retrieval candidate."""
        return Candidate(
            chunk_id=row["chunk_id"],
            document_id=row["document_id"],
            title=row["title"],
            url=row["url"],
            source=row["source"],
            published_at=row["published_at"],
            text=row["text"],
            score=score,
            route_scores={route: score},
        )

    def _searchable_text(self, row: sqlite3.Row) -> str:
        """Combine title, source, and chunk text for recall-time matching."""
        return f"{row['title'] or ''}\n{row['source'] or ''}\n{row['text']}"

    def _embed_query(self, query: str) -> list[float]:
        """Embed the query with DashScope when configured, otherwise use local hash vectors."""
        if self.settings and self.settings.dashscope_api_key:
            try:
                embeddings = DashScopeEmbeddings(
                    model=self.settings.qwen_embedding_model,
                    dashscope_api_key=self.settings.dashscope_api_key,
                )
                return embeddings.embed_query(query)
            except Exception:
                return hashed_embedding(query)
        return hashed_embedding(query)
