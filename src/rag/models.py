from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class DocumentSection(BaseModel):
    """A parsed section or page extracted from a source document."""

    content: str
    section: str = "Document"
    page: int | None = None


class ParsedDocument(BaseModel):
    """Normalized document output from PDF, Markdown, HTML, or text loaders."""

    source: str
    title: str
    doc_type: str
    sections: list[DocumentSection]
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """A single indexed text chunk with full provenance metadata."""

    chunk_id: str
    doc_id: str
    source: str
    title: str
    section: str
    page: int | None = None
    chunk_index: int
    content: str
    content_hash: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] | None = None


class RetrievedChunk(BaseModel):
    """A chunk scored through dense, sparse, RRF, and reranking stages."""

    chunk: Chunk
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    dense_rank: int | None = None
    sparse_rank: int | None = None


class Citation(BaseModel):
    """Verified inline citation pointing back to a retrieved source chunk."""

    index: int
    chunk_id: str
    source: str
    title: str
    section: str
    page: int | None = None
    score: float
    snippet: str


class StageTimings(BaseModel):
    """Per-stage latency breakdown in milliseconds."""

    rewrite_ms: float = 0.0
    retrieve_dense_ms: float = 0.0
    retrieve_sparse_ms: float = 0.0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    generate_ms: float = 0.0
    total_ms: float = 0.0


class TokenUsage(BaseModel):
    """Token consumption and estimated USD cost for a query."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


class IngestTextRequest(BaseModel):
    """JSON payload for ingesting raw text/markdown/HTML without multipart upload."""

    source: str = Field(..., min_length=1, max_length=255)
    title: str | None = None
    content: str = Field(..., min_length=1)
    doc_type: str = Field(default="markdown", pattern="^(markdown|html|text)$")
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestResponse(BaseModel):
    doc_id: str
    source: str
    title: str
    doc_type: str
    chunks_indexed: int
    latency_ms: float


class DocumentSummary(BaseModel):
    doc_id: str
    source: str
    title: str
    doc_type: str
    chunk_count: int
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    source_filter: str | None = None
    retrieval_mode: str = Field(default="hybrid", pattern="^(hybrid|dense|sparse)$")
    stream: bool = False


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    rewritten_query: str
    refused: bool = False
    refusal_reason: str | None = None
    degraded: bool = False
    warnings: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    retrieved_count: int = 0
    timings: StageTimings = Field(default_factory=StageTimings)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    trace_id: str | None = None


class ComponentHealth(BaseModel):
    status: str
    latency_ms: float | None = None
    detail: str | None = None


class HealthResponse(BaseModel):
    status: str
    version: str
    storage_backend: str
    indexed_documents: int = 0
    indexed_chunks: int = 0
    components: dict[str, ComponentHealth] = Field(default_factory=dict)
