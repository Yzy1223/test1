from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    rag_db_path: str = Field(default="data/rag.sqlite3", alias="RAG_DB_PATH")
    dashscope_api_key: str | None = Field(default=None, alias="DASHSCOPE_API_KEY")
    qwen_chat_model: str = Field(default="qwen-plus", alias="QWEN_CHAT_MODEL")
    qwen_embedding_model: str = Field(default="text-embedding-v4", alias="QWEN_EMBEDDING_MODEL")
    qwen_rerank_model: str = Field(default="qwen3-rerank", alias="QWEN_RERANK_MODEL")
    qwen_rerank_url: str = Field(
        default="https://dashscope.aliyuncs.com/compatible-api/v1/reranks",
        alias="QWEN_RERANK_URL",
    )
    recall_per_route: int = Field(default=30, alias="RECALL_PER_ROUTE")
    rerank_top_n: int = Field(default=8, alias="RERANK_TOP_N")
    final_top_k: int = Field(default=5, alias="FINAL_TOP_K")


@lru_cache
def get_settings() -> Settings:
    """Load environment-backed settings once per process."""
    return Settings()
