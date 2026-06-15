from __future__ import annotations

import json
from dataclasses import dataclass

from fastapi import HTTPException
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models.tongyi import ChatTongyi

from serve.config import Settings
from serve.memory import RecentConversationMemory
from serve.rerankers import NoopReranker, QwenReranker
from serve.retrieval import MultiRouteRetriever
from serve.schemas import RetrievedContext


INTENT_LABELS = {
    "policy": "政策变化、法规、战略、政府文件相关问题",
    "news": "矿业新闻、公司事件、项目进展相关问题",
    "price": "价格、行情、库存、金属走势相关问题",
    "source_check": "询问来源、引用、数据质量或覆盖数量",
    "general": "无法归入以上类别的一般问答",
}


@dataclass
class LangChainRagResult:
    """Structured result returned by the LangChain RAG service."""

    answer: str
    contexts: list[RetrievedContext]
    reranker: str
    intent: str
    memory_turns: int


class LangChainRagService:
    """LangChain-based backend for intent detection, retrieval, memory, and QA."""

    def __init__(self, settings: Settings, memory: RecentConversationMemory) -> None:
        """Configure the service with shared settings and memory."""
        self.settings = settings
        self.memory = memory
        self.llm = self._build_chat_model()

    async def answer(self, question: str, session_id: str, top_k: int) -> LangChainRagResult:
        """Run intent detection, retrieval/reranking, and grounded answer generation."""
        intent = await self.detect_intent(question)
        contexts, reranker_name = await self.retrieve_contexts(question, top_k)
        answer = await self.generate_answer(question, session_id, intent, contexts)
        self.memory.add_turn(session_id, question, answer)
        return LangChainRagResult(
            answer=answer,
            contexts=contexts,
            reranker=reranker_name,
            intent=intent,
            memory_turns=self.memory.count(session_id),
        )

    async def detect_intent(self, question: str) -> str:
        """Classify the user's query into a small routing intent set."""
        if not self.llm:
            return self._keyword_intent(question)

        labels = "\n".join(f"- {key}: {value}" for key, value in INTENT_LABELS.items())
        messages = [
            SystemMessage(
                content=(
                    "你是矿业 RAG 系统的意图识别器。"
                    "只能返回 JSON，不要返回解释。格式：{\"intent\":\"policy|news|price|source_check|general\"}。"
                )
            ),
            HumanMessage(content=f"可选意图：\n{labels}\n\n用户问题：{question}"),
        ]
        try:
            response = await self.llm.ainvoke(messages)
            payload = json.loads(str(response.content).strip())
            intent = payload.get("intent", "general")
            return intent if intent in INTENT_LABELS else "general"
        except Exception:
            return self._keyword_intent(question)

    async def retrieve_contexts(self, question: str, top_k: int) -> tuple[list[RetrievedContext], str]:
        """Retrieve candidates with multi-route recall and rerank the final context list."""
        retriever = MultiRouteRetriever(
            self.settings.rag_db_path,
            per_route=self.settings.recall_per_route,
            settings=self.settings,
        )
        try:
            candidates = retriever.retrieve(question, limit=max(self.settings.rerank_top_n * 4, 30))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        if self.settings.dashscope_api_key:
            reranker = QwenReranker(
                api_key=self.settings.dashscope_api_key,
                model=self.settings.qwen_rerank_model,
                url=self.settings.qwen_rerank_url,
            )
        else:
            reranker = NoopReranker()

        reranked = await reranker.rerank(question, candidates, top_n=max(top_k, self.settings.rerank_top_n))
        contexts = [
            RetrievedContext(
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                title=item.title,
                url=item.url,
                source=item.source,
                published_at=item.published_at,
                text=item.text,
                score=item.score,
                route_scores=item.route_scores,
            )
            for item in reranked[:top_k]
        ]
        return contexts, reranker.name

    async def generate_answer(
        self,
        question: str,
        session_id: str,
        intent: str,
        contexts: list[RetrievedContext],
    ) -> str:
        """Generate a natural-language answer grounded only in retrieved contexts."""
        if not contexts:
            return "没有检索到足够相关的资料，建议扩大时间范围或补充数据源后再问。"
        if not self.llm:
            return self._template_answer(contexts)

        context_text = self._render_contexts(contexts)
        memory_text = self.memory.render(session_id)
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    (
                        "你是矿业情报 RAG 助手。请只根据给定上下文回答，"
                        "不要编造上下文中没有的信息。若资料不足，要明确说明不足。"
                        "回答使用中文，结尾列出引用编号。"
                    ),
                ),
                (
                    "human",
                    (
                        "意图：{intent}\n"
                        "最近 5 轮会话：\n{memory}\n\n"
                        "检索上下文：\n{contexts}\n\n"
                        "用户问题：{question}"
                    ),
                ),
            ]
        )
        chain = prompt | self.llm
        try:
            response = await chain.ainvoke(
                {
                    "intent": intent,
                    "memory": memory_text,
                    "contexts": context_text,
                    "question": question,
                }
            )
            return str(response.content).strip()
        except Exception:
            return self._template_answer(contexts)

    def _build_chat_model(self) -> ChatTongyi | None:
        """Create the DashScope Qwen chat model when an API key is available."""
        if not self.settings.dashscope_api_key:
            return None
        return ChatTongyi(
            model_name=self.settings.qwen_chat_model,
            dashscope_api_key=self.settings.dashscope_api_key,
            top_p=0.1,
        )

    def _keyword_intent(self, question: str) -> str:
        """Fallback intent classifier used when the LLM is unavailable."""
        if any(word in question for word in ("价格", "行情", "库存", "铜", "锌", "镍", "锂价")):
            return "price"
        if any(word in question for word in ("政策", "战略", "出口", "法规", "审批")):
            return "policy"
        if any(word in question for word in ("来源", "引用", "覆盖", "多少条", "数据质量")):
            return "source_check"
        if any(word in question for word in ("新闻", "项目", "公司", "矿山", "扩产")):
            return "news"
        return "general"

    def _render_contexts(self, contexts: list[RetrievedContext]) -> str:
        """Render retrieved contexts with stable citation numbers."""
        lines: list[str] = []
        for index, context in enumerate(contexts, start=1):
            source = context.title or context.source or context.url or context.document_id
            lines.append(
                f"[{index}] title={source}; url={context.url or '无'}; "
                f"published_at={context.published_at or '未知'}; text={context.text}"
            )
        return "\n\n".join(lines)

    def _template_answer(self, contexts: list[RetrievedContext]) -> str:
        """Fallback answer builder used when no chat model is configured."""
        lines = ["基于当前检索到的资料，答案要点如下："]
        for index, context in enumerate(contexts[:3], start=1):
            snippet = " ".join(context.text.split())[:220]
            source = context.title or context.source or context.url or context.document_id
            lines.append(f"{index}. {snippet}（来源：{source}）")
        lines.append("请结合返回的 contexts 字段查看完整引用与分数。")
        return "\n".join(lines)
