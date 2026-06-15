from __future__ import annotations

from fastapi import FastAPI

from serve.config import get_settings
from serve.langchain_rag import LangChainRagService
from serve.memory import RecentConversationMemory
from serve.schemas import QueryRequest, QueryResponse

app = FastAPI(title="Mining RAG Service")
memory = RecentConversationMemory(max_turns=5)


@app.get("/health")
def health() -> dict[str, str]:
    """Return a lightweight liveness response for health checks."""
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """Run LangChain intent detection, retrieval, reranking, memory, and QA."""
    settings = get_settings()
    top_k = request.top_k or settings.final_top_k
    service = LangChainRagService(settings=settings, memory=memory)
    result = await service.answer(request.question, request.session_id, top_k)
    return QueryResponse(
        question=request.question,
        answer=result.answer,
        contexts=result.contexts,
        reranker=result.reranker,
        intent=result.intent,
        session_id=request.session_id,
        memory_turns=result.memory_turns,
    )
