from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=20)
    session_id: str = Field(default="default", min_length=1, max_length=100)


class RetrievedContext(BaseModel):
    chunk_id: str
    document_id: str
    title: str | None = None
    url: str | None = None
    source: str | None = None
    published_at: str | None = None
    text: str
    score: float
    route_scores: dict[str, float] = Field(default_factory=dict)


class QueryResponse(BaseModel):
    question: str
    answer: str
    contexts: list[RetrievedContext]
    reranker: str
    intent: str | None = None
    session_id: str = "default"
    memory_turns: int = 0
