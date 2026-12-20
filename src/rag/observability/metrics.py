from __future__ import annotations

from prometheus_client import Counter, Histogram, generate_latest

from rag.models import StageTimings, TokenUsage

RAG_QUERIES_TOTAL = Counter(
    "rag_queries_total",
    "Total RAG queries processed",
    ["status", "refused", "degraded", "retrieval_mode"],
)

RAG_STAGE_LATENCY_SECONDS = Histogram(
    "rag_stage_latency_seconds",
    "Latency per RAG pipeline stage in seconds",
    ["stage"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

RAG_TOKENS_TOTAL = Counter(
    "rag_tokens_total",
    "Total LLM tokens consumed",
    ["type"],
)

RAG_COST_USD_TOTAL = Counter(
    "rag_cost_usd_total",
    "Estimated cumulative LLM cost in USD",
)

RAG_INGESTED_CHUNKS_TOTAL = Counter(
    "rag_ingested_chunks_total",
    "Total chunks indexed by document type",
    ["doc_type"],
)

RAG_RATE_LIMITED_TOTAL = Counter(
    "rag_rate_limited_total",
    "Total requests rejected by rate limiting",
)


def record_query_metrics(
    *,
    status: str,
    refused: bool,
    degraded: bool,
    retrieval_mode: str,
    timings: StageTimings,
    usage: TokenUsage,
) -> None:
    RAG_QUERIES_TOTAL.labels(
        status=status,
        refused=str(refused).lower(),
        degraded=str(degraded).lower(),
        retrieval_mode=retrieval_mode,
    ).inc()

    stage_map = {
        "rewrite": timings.rewrite_ms,
        "retrieve_dense": timings.retrieve_dense_ms,
        "retrieve_sparse": timings.retrieve_sparse_ms,
        "fusion": timings.fusion_ms,
        "rerank": timings.rerank_ms,
        "generate": timings.generate_ms,
        "total": timings.total_ms,
    }
    for stage, ms in stage_map.items():
        if ms > 0:
            RAG_STAGE_LATENCY_SECONDS.labels(stage=stage).observe(ms / 1000.0)

    if usage.prompt_tokens > 0:
        RAG_TOKENS_TOTAL.labels(type="prompt").inc(usage.prompt_tokens)
    if usage.completion_tokens > 0:
        RAG_TOKENS_TOTAL.labels(type="completion").inc(usage.completion_tokens)
    if usage.estimated_cost_usd > 0:
        RAG_COST_USD_TOTAL.inc(usage.estimated_cost_usd)


def render_prometheus_metrics() -> bytes:
    return generate_latest()
