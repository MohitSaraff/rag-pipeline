from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All pipeline knobs are environment-driven so nothing is hardcoded."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Service
    app_name: str = "rag-pipeline"
    environment: str = "development"
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = 8000

    # Storage
    storage_backend: Literal["postgres", "memory"] = "postgres"
    database_url: str = "postgresql://rag:rag@localhost:5432/ragdb"
    db_pool_min_size: int = 2
    db_pool_max_size: int = 10
    db_timeout_seconds: float = 5.0

    # Ingestion & chunking
    chunk_size: int = Field(default=700, ge=100, le=8000)
    chunk_overlap: int = Field(default=120, ge=0, le=2000)
    min_chunk_chars: int = Field(default=40, ge=1)
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, ge=1024)

    # Embeddings
    embedding_provider: Literal["openai", "local", "deterministic"] = "deterministic"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = Field(default=384, ge=64, le=3072)
    embedding_batch_size: int = Field(default=32, ge=1, le=256)

    # Hybrid retrieval & RRF
    dense_top_k: int = Field(default=15, ge=1, le=100)
    sparse_top_k: int = Field(default=15, ge=1, le=100)
    fusion_top_k: int = Field(default=12, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1, le=500)
    dense_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    sparse_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    min_retrieval_score: float = Field(default=0.0, ge=0.0, le=1.0)

    # Reranking
    reranker_provider: Literal["cohere", "cross_encoder", "lexical"] = "lexical"
    reranker_model: str = "BAAI/bge-reranker-base"
    final_top_k: int = Field(default=5, ge=1, le=50)
    rerank_score_threshold: float = Field(default=0.18, ge=0.0, le=1.0)
    cohere_api_key: str | None = None

    # Generation / LLM
    llm_provider: Literal["openai", "extractive"] = "extractive"
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=600, ge=32, le=4096)
    llm_timeout_seconds: float = Field(default=30.0, ge=1.0, le=120.0)
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    llm_prompt_cost_per_1m: float = 0.15
    llm_completion_cost_per_1m: float = 0.60

    # Guardrails
    enable_query_rewrite: bool = True
    llm_query_rewrite: bool = False
    max_query_chars: int = Field(default=1000, ge=10, le=10000)
    min_confidence_score: float = Field(default=0.18, ge=0.0, le=1.0)
    rate_limit_enabled: bool = True
    rate_limit_requests: int = Field(default=60, ge=1)
    rate_limit_window_seconds: int = Field(default=60, ge=1)
    trust_proxy_headers: bool = False
    graceful_degradation: bool = True

    # Observability
    otel_enabled: bool = True
    otel_service_name: str = "rag-pipeline"
    otel_exporter_otlp_endpoint: str | None = None
    otel_console_export: bool = False

    def effective_embedding_dimensions(self) -> int:
        if self.embedding_provider == "openai":
            if self.embedding_model == "text-embedding-3-large":
                return min(self.embedding_dimensions, 3072)
            return min(self.embedding_dimensions, 1536)
        return self.embedding_dimensions


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
