from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

from rag.config import Settings
from rag.ingestion.embeddings import EmbeddingProvider
from rag.models import Chunk, RetrievedChunk
from rag.storage.base import StorageError, VectorStore


@dataclass
class RetrievalResult:
    candidates: list[RetrievedChunk]
    dense_ms: float = 0.0
    sparse_ms: float = 0.0
    fusion_ms: float = 0.0
    degraded: bool = False
    warnings: list[str] = field(default_factory=list)


def reciprocal_rank_fusion(
    dense_results: list[tuple[Chunk, float]],
    sparse_results: list[tuple[Chunk, float]],
    *,
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
    top_k: int = 12,
    min_retrieval_score: float = 0.0,
) -> list[RetrievedChunk]:
    """Fuse dense and sparse ranked lists using weighted Reciprocal Rank Fusion (RRF)."""
    merged: dict[str, RetrievedChunk] = {}

    for rank, (chunk, score) in enumerate(dense_results, start=1):
        if score < min_retrieval_score:
            continue
        item = merged.get(chunk.chunk_id)
        if item is None:
            item = RetrievedChunk(chunk=chunk)
            merged[chunk.chunk_id] = item
        item.dense_score = round(score, 6)
        item.dense_rank = rank
        item.rrf_score += dense_weight / (rrf_k + rank)

    for rank, (chunk, score) in enumerate(sparse_results, start=1):
        if score <= 0.0:
            continue
        item = merged.get(chunk.chunk_id)
        if item is None:
            item = RetrievedChunk(chunk=chunk)
            merged[chunk.chunk_id] = item
        item.sparse_score = round(score, 6)
        item.sparse_rank = rank
        item.rrf_score += sparse_weight / (rrf_k + rank)

    fused = sorted(
        merged.values(),
        key=lambda item: (item.rrf_score, item.dense_score or 0.0, item.sparse_score or 0.0),
        reverse=True,
    )
    for item in fused:
        item.rrf_score = round(item.rrf_score, 6)
    return fused[:top_k]


class HybridRetriever:
    """Runs dense (pgvector) and sparse (tsvector/BM25) retrieval in parallel with RRF fusion."""

    def __init__(
        self,
        store: VectorStore,
        embedder: EmbeddingProvider,
        settings: Settings,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.settings = settings

    async def _run_dense(
        self, query: str, source_filter: str | None
    ) -> tuple[list[tuple[Chunk, float]], float]:
        start = time.perf_counter()
        embedding = await self.embedder.embed_query(query)
        results = await self.store.dense_search(
            query_embedding=embedding,
            top_k=self.settings.dense_top_k,
            source_filter=source_filter,
        )
        return results, (time.perf_counter() - start) * 1000.0

    async def _run_sparse(
        self, query: str, source_filter: str | None
    ) -> tuple[list[tuple[Chunk, float]], float]:
        start = time.perf_counter()
        results = await self.store.sparse_search(
            query_text=query,
            top_k=self.settings.sparse_top_k,
            source_filter=source_filter,
        )
        return results, (time.perf_counter() - start) * 1000.0

    async def retrieve(
        self,
        query: str,
        *,
        source_filter: str | None = None,
        retrieval_mode: str = "hybrid",
    ) -> RetrievalResult:
        warnings: list[str] = []
        degraded = False
        dense_results: list[tuple[Chunk, float]] = []
        sparse_results: list[tuple[Chunk, float]] = []
        dense_ms = 0.0
        sparse_ms = 0.0

        run_dense = retrieval_mode in {"hybrid", "dense"}
        run_sparse = retrieval_mode in {"hybrid", "sparse"}

        tasks: list[asyncio.Future | asyncio.Task] = []
        task_names: list[str] = []
        if run_dense:
            tasks.append(asyncio.create_task(self._run_dense(query, source_filter)))
            task_names.append("dense")
        if run_sparse:
            tasks.append(asyncio.create_task(self._run_sparse(query, source_filter)))
            task_names.append("sparse")

        outcomes = await asyncio.gather(*tasks, return_exceptions=True)
        errors: list[tuple[str, BaseException]] = []

        for name, outcome in zip(task_names, outcomes, strict=False):
            if isinstance(outcome, BaseException):
                errors.append((name, outcome))
                continue
            res, elapsed_ms = outcome
            if name == "dense":
                dense_results, dense_ms = res, elapsed_ms
            else:
                sparse_results, sparse_ms = res, elapsed_ms

        if len(errors) == len(tasks):
            details = "; ".join(f"{name}: {err}" for name, err in errors)
            raise StorageError(f"All retrieval paths failed ({details})")

        if errors:
            if not self.settings.graceful_degradation:
                name, err = errors[0]
                raise StorageError(f"Retrieval path '{name}' failed: {err}") from err
            degraded = True
            for name, err in errors:
                warnings.append(f"{name}_retrieval_failed: {err}")

        fusion_start = time.perf_counter()
        candidates = reciprocal_rank_fusion(
            dense_results,
            sparse_results,
            rrf_k=self.settings.rrf_k,
            dense_weight=self.settings.dense_weight if run_dense else 0.0,
            sparse_weight=self.settings.sparse_weight if run_sparse else 0.0,
            top_k=self.settings.fusion_top_k,
            min_retrieval_score=self.settings.min_retrieval_score,
        )
        fusion_ms = (time.perf_counter() - fusion_start) * 1000.0

        return RetrievalResult(
            candidates=candidates,
            dense_ms=round(dense_ms, 2),
            sparse_ms=round(sparse_ms, 2),
            fusion_ms=round(fusion_ms, 2),
            degraded=degraded,
            warnings=warnings,
        )
