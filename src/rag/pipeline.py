from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from rag.config import Settings
from rag.generation import (
    ExtractiveLLMProvider,
    LLMError,
    LLMProvider,
    build_llm_provider,
    verify_and_extract_citations,
)
from rag.guardrails import QueryRewriter
from rag.ingestion import (
    EmbeddingProvider,
    build_embedding_provider,
    chunk_document,
    load_document,
    load_file,
    stable_doc_id,
)
from rag.models import (
    ComponentHealth,
    HealthResponse,
    IngestResponse,
    ParsedDocument,
    QueryRequest,
    QueryResponse,
    RetrievedChunk,
    StageTimings,
    TokenUsage,
)
from rag.observability import (
    RAG_INGESTED_CHUNKS_TOTAL,
    current_trace_id,
    get_tracer,
    record_query_metrics,
)
from rag.reranking import Reranker, build_reranker
from rag.retrieval import HybridRetriever
from rag.storage import StorageError, VectorStore, build_vector_store

logger = logging.getLogger(__name__)

REFUSAL_MESSAGE = (
    "I don't have enough high-confidence evidence in the indexed documents to answer that reliably. "
    "Try rephrasing your question or ingesting the relevant documentation."
)

INJECTION_REFUSAL_MESSAGE = (
    "Request blocked by prompt-injection guardrail. Please ask a direct question about the indexed documents."
)


class RAGPipeline:
    """End-to-end production RAG orchestrator with tracing, metrics, and graceful degradation."""

    def __init__(
        self,
        settings: Settings,
        *,
        store: VectorStore | None = None,
        embedder: EmbeddingProvider | None = None,
        reranker: Reranker | None = None,
        llm: LLMProvider | None = None,
    ) -> None:
        self.settings = settings
        self.store = store or build_vector_store(settings)
        self.embedder = embedder or build_embedding_provider(settings)
        self.reranker = reranker or build_reranker(settings)
        self.llm = llm or build_llm_provider(settings)
        self._fallback_llm = ExtractiveLLMProvider(settings)
        self.retriever = HybridRetriever(self.store, self.embedder, settings)
        self.rewriter = QueryRewriter(settings)
        self.tracer = get_tracer(settings.otel_service_name)

    async def initialize(self) -> None:
        await self.store.initialize()

    async def close(self) -> None:
        await self.store.close()

    async def ingest_parsed(self, doc: ParsedDocument) -> IngestResponse:
        start = time.perf_counter()
        with self.tracer.start_as_current_span("rag.ingest") as span:
            span.set_attribute("rag.source", doc.source)
            span.set_attribute("rag.doc_type", doc.doc_type)

            chunks = chunk_document(
                doc,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
                min_chunk_chars=self.settings.min_chunk_chars,
            )
            if not chunks:
                raise ValueError(
                    f"Document '{doc.source}' produced 0 indexable chunks "
                    f"(min_chunk_chars={self.settings.min_chunk_chars})."
                )

            texts = [f"{c.title} — {c.section}\n{c.content}" for c in chunks]
            embeddings = await self.embedder.embed_documents(texts)
            for chunk, vec in zip(chunks, embeddings, strict=False):
                chunk.embedding = vec

            count = await self.store.upsert_document(doc, chunks)
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            span.set_attribute("rag.chunks_indexed", count)
            span.set_attribute("rag.latency_ms", elapsed_ms)

            RAG_INGESTED_CHUNKS_TOTAL.labels(doc_type=doc.doc_type).inc(count)
            logger.info(
                "document_ingested",
                extra={
                    "source": doc.source,
                    "doc_type": doc.doc_type,
                    "chunks_indexed": count,
                    "latency_ms": elapsed_ms,
                },
            )
            return IngestResponse(
                doc_id=stable_doc_id(doc.source),
                source=doc.source,
                title=doc.title,
                doc_type=doc.doc_type,
                chunks_indexed=count,
                latency_ms=elapsed_ms,
            )

    async def ingest_bytes(
        self,
        content: bytes | str,
        source: str,
        doc_type: str | None = None,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> IngestResponse:
        doc = load_document(content, source=source, doc_type=doc_type, title=title)
        if metadata:
            doc.metadata.update(metadata)
        return await self.ingest_parsed(doc)

    async def ingest_file(self, path: str | Path) -> IngestResponse:
        doc = load_file(path)
        return await self.ingest_parsed(doc)

    async def _retrieve_and_rerank(
        self,
        request: QueryRequest,
    ) -> tuple[
        str,
        list[RetrievedChunk],
        StageTimings,
        bool,
        list[str],
        bool,
        str | None,
        float,
    ]:
        timings = StageTimings()
        warnings: list[str] = []
        degraded = False

        # 1. Query rewrite + injection guardrail
        with self.tracer.start_as_current_span("rag.rewrite") as span:
            t0 = time.perf_counter()
            rw = await self.rewriter.rewrite(request.query)
            timings.rewrite_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            span.set_attribute("rag.rewritten_query_length", len(rw.rewritten_query))
            span.set_attribute("rag.injection_detected", rw.injection_detected)

        if rw.was_truncated:
            warnings.append("query_truncated_to_max_chars")
        if rw.injection_detected:
            return (
                rw.rewritten_query,
                [],
                timings,
                False,
                warnings + ["prompt_injection_blocked"],
                True,
                "prompt_injection_detected",
                0.0,
            )

        # 2. Hybrid retrieval (dense + sparse + RRF)
        with self.tracer.start_as_current_span("rag.retrieve") as span:
            span.set_attribute("rag.retrieval_mode", request.retrieval_mode)
            ret = await self.retriever.retrieve(
                rw.rewritten_query,
                source_filter=request.source_filter,
                retrieval_mode=request.retrieval_mode,
            )
            timings.retrieve_dense_ms = ret.dense_ms
            timings.retrieve_sparse_ms = ret.sparse_ms
            timings.fusion_ms = ret.fusion_ms
            degraded = degraded or ret.degraded
            warnings.extend(ret.warnings)
            span.set_attribute("rag.candidates_count", len(ret.candidates))

        if not ret.candidates:
            return (
                rw.rewritten_query,
                [],
                timings,
                degraded,
                warnings,
                True,
                "no_matching_documents",
                0.0,
            )

        # 3. Cross-encoder / lexical reranking with threshold filtering
        final_top_k = request.top_k or self.settings.final_top_k
        with self.tracer.start_as_current_span("rag.rerank") as span:
            t_rr = time.perf_counter()
            try:
                reranked = await self.reranker.rerank(
                    rw.rewritten_query, ret.candidates, top_k=final_top_k
                )
            except Exception as exc:
                if not self.settings.graceful_degradation:
                    raise
                degraded = True
                warnings.append(f"reranker_failed_fallback_to_rrf: {exc}")
                max_rrf = max((c.rrf_score for c in ret.candidates), default=1.0) or 1.0
                reranked = [
                    c.model_copy(update={"rerank_score": round(c.rrf_score / max_rrf, 6)})
                    for c in ret.candidates[:final_top_k]
                ]
            timings.rerank_ms = round((time.perf_counter() - t_rr) * 1000.0, 2)
            span.set_attribute("rag.reranker", self.reranker.name)
            span.set_attribute("rag.reranked_count", len(reranked))

        top_confidence = reranked[0].rerank_score if reranked else 0.0
        filtered = [
            item
            for item in reranked
            if item.rerank_score >= self.settings.rerank_score_threshold
        ]

        if not filtered or top_confidence < self.settings.min_confidence_score:
            return (
                rw.rewritten_query,
                [],
                timings,
                degraded,
                warnings,
                True,
                "low_retrieval_confidence",
                round(top_confidence, 4),
            )

        return (
            rw.rewritten_query,
            filtered,
            timings,
            degraded,
            warnings,
            False,
            None,
            round(top_confidence, 4),
        )

    async def query(self, request: QueryRequest) -> QueryResponse:
        total_start = time.perf_counter()
        with self.tracer.start_as_current_span("rag.query") as root_span:
            trace_id = current_trace_id()
            root_span.set_attribute("rag.query_length", len(request.query))
            root_span.set_attribute("rag.retrieval_mode", request.retrieval_mode)

            try:
                (
                    rewritten_query,
                    chunks,
                    timings,
                    degraded,
                    warnings,
                    refused,
                    refusal_reason,
                    confidence,
                ) = await self._retrieve_and_rerank(request)
            except StorageError as exc:
                total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
                record_query_metrics(
                    status="error",
                    refused=False,
                    degraded=True,
                    retrieval_mode=request.retrieval_mode,
                    timings=StageTimings(total_ms=total_ms),
                    usage=TokenUsage(),
                )
                logger.error("rag_storage_error", extra={"error": str(exc), "latency_ms": total_ms})
                raise

            if refused:
                timings.total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
                answer = (
                    INJECTION_REFUSAL_MESSAGE
                    if refusal_reason == "prompt_injection_detected"
                    else REFUSAL_MESSAGE
                )
                root_span.set_attribute("rag.refused", True)
                root_span.set_attribute("rag.refusal_reason", refusal_reason or "")
                record_query_metrics(
                    status="ok",
                    refused=True,
                    degraded=degraded,
                    retrieval_mode=request.retrieval_mode,
                    timings=timings,
                    usage=TokenUsage(),
                )
                logger.info(
                    "rag_query_refused",
                    extra={
                        "refusal_reason": refusal_reason,
                        "confidence": confidence,
                        "total_ms": timings.total_ms,
                    },
                )
                return QueryResponse(
                    answer=answer,
                    citations=[],
                    rewritten_query=rewritten_query,
                    refused=True,
                    refusal_reason=refusal_reason,
                    degraded=degraded,
                    warnings=warnings,
                    confidence=confidence,
                    retrieved_count=0,
                    timings=timings,
                    usage=TokenUsage(),
                    trace_id=trace_id,
                )

            # 4. Grounded generation + citation verification
            with self.tracer.start_as_current_span("rag.generate") as gen_span:
                t_gen = time.perf_counter()
                try:
                    gen = await self.llm.generate(rewritten_query, chunks)
                except LLMError as exc:
                    if not self.settings.graceful_degradation:
                        raise
                    degraded = True
                    warnings.append(f"llm_failed_extractive_fallback: {exc}")
                    gen = await self._fallback_llm.generate(rewritten_query, chunks)
                timings.generate_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)
                gen_span.set_attribute("rag.llm_provider", self.llm.name)
                gen_span.set_attribute("rag.prompt_tokens", gen.usage.prompt_tokens)
                gen_span.set_attribute("rag.completion_tokens", gen.usage.completion_tokens)
                gen_span.set_attribute("rag.cost_usd", gen.usage.estimated_cost_usd)

            answer, citations, cite_warnings = verify_and_extract_citations(gen.answer, chunks)
            warnings.extend(cite_warnings)
            timings.total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)

            root_span.set_attribute("rag.refused", False)
            root_span.set_attribute("rag.degraded", degraded)
            root_span.set_attribute("rag.citations_count", len(citations))
            root_span.set_attribute("rag.total_ms", timings.total_ms)

            record_query_metrics(
                status="ok",
                refused=False,
                degraded=degraded,
                retrieval_mode=request.retrieval_mode,
                timings=timings,
                usage=gen.usage,
            )
            logger.info(
                "rag_query_completed",
                extra={
                    "confidence": confidence,
                    "retrieved_count": len(chunks),
                    "citations_count": len(citations),
                    "degraded": degraded,
                    "total_ms": timings.total_ms,
                    "total_tokens": gen.usage.total_tokens,
                    "cost_usd": gen.usage.estimated_cost_usd,
                },
            )
            return QueryResponse(
                answer=answer,
                citations=citations,
                rewritten_query=rewritten_query,
                refused=False,
                degraded=degraded,
                warnings=warnings,
                confidence=confidence,
                retrieved_count=len(chunks),
                timings=timings,
                usage=gen.usage,
                trace_id=trace_id,
            )

    async def query_stream(self, request: QueryRequest) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Yield (event_name, json_payload) pairs for SSE streaming."""
        total_start = time.perf_counter()
        with self.tracer.start_as_current_span("rag.query.stream"):
            trace_id = current_trace_id()
            (
                rewritten_query,
                chunks,
                timings,
                degraded,
                warnings,
                refused,
                refusal_reason,
                confidence,
            ) = await self._retrieve_and_rerank(request)

            yield (
                "metadata",
                {
                    "rewritten_query": rewritten_query,
                    "confidence": confidence,
                    "retrieved_count": len(chunks),
                    "degraded": degraded,
                    "warnings": warnings,
                    "trace_id": trace_id,
                },
            )

            if refused:
                answer = (
                    INJECTION_REFUSAL_MESSAGE
                    if refusal_reason == "prompt_injection_detected"
                    else REFUSAL_MESSAGE
                )
                timings.total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
                yield ("token", {"text": answer})
                yield (
                    "done",
                    {
                        "refused": True,
                        "refusal_reason": refusal_reason,
                        "citations": [],
                        "timings": timings.model_dump(),
                        "usage": TokenUsage().model_dump(),
                    },
                )
                record_query_metrics(
                    status="ok",
                    refused=True,
                    degraded=degraded,
                    retrieval_mode=request.retrieval_mode,
                    timings=timings,
                    usage=TokenUsage(),
                )
                return

            t_gen = time.perf_counter()
            collected: list[str] = []
            final_usage = TokenUsage()
            try:
                async for token, maybe_usage in self.llm.stream(rewritten_query, chunks):
                    if token:
                        collected.append(token)
                        yield ("token", {"text": token})
                    if maybe_usage is not None:
                        final_usage = maybe_usage
            except LLMError as exc:
                if collected:
                    yield ("error", {"error": f"LLM stream interrupted mid-response: {exc}"})
                    return
                if not self.settings.graceful_degradation:
                    raise
                degraded = True
                warnings.append(f"llm_stream_failed_extractive_fallback: {exc}")
                async for token, maybe_usage in self._fallback_llm.stream(rewritten_query, chunks):
                    if token:
                        collected.append(token)
                        yield ("token", {"text": token})
                    if maybe_usage is not None:
                        final_usage = maybe_usage

            timings.generate_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)
            timings.total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)

            full_answer = "".join(collected)
            _, citations, cite_warnings = verify_and_extract_citations(full_answer, chunks)
            warnings.extend(cite_warnings)

            yield ("citations", {"citations": [c.model_dump() for c in citations]})
            yield (
                "done",
                {
                    "refused": False,
                    "degraded": degraded,
                    "warnings": warnings,
                    "timings": timings.model_dump(),
                    "usage": final_usage.model_dump(),
                    "trace_id": trace_id,
                },
            )
            record_query_metrics(
                status="ok",
                refused=False,
                degraded=degraded,
                retrieval_mode=request.retrieval_mode,
                timings=timings,
                usage=final_usage,
            )

    async def health(self) -> HealthResponse:
        store_health = await self.store.health_check()
        docs_count, chunks_count = (0, 0)
        if store_health.status == "healthy":
            try:
                docs_count, chunks_count = await self.store.stats()
            except StorageError:
                store_health = ComponentHealth(status="degraded", detail="stats query failed")

        components = {
            "vector_store": store_health,
            "embedder": ComponentHealth(
                status="healthy",
                detail=f"{self.embedder.name} ({self.embedder.dimensions}d)",
            ),
            "reranker": ComponentHealth(status="healthy", detail=self.reranker.name),
            "llm": ComponentHealth(status="healthy", detail=self.llm.name),
        }
        overall = "healthy" if store_health.status == "healthy" else "degraded"
        return HealthResponse(
            status=overall,
            version="0.1.0",
            storage_backend=self.settings.storage_backend,
            indexed_documents=docs_count,
            indexed_chunks=chunks_count,
            components=components,
        )
