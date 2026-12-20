from __future__ import annotations

import math
import re
import time
from collections import Counter
from datetime import datetime, timezone

import numpy as np

from rag.ingestion.chunker import stable_doc_id
from rag.models import Chunk, ComponentHealth, DocumentSummary, ParsedDocument
from rag.storage.base import StorageError, VectorStore

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_\-\.]*")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "of", "on", "or", "should",
    "that", "the", "this", "to", "what", "when", "where", "which", "who", "why", "with",
}


def _tokenize(text: str) -> list[str]:
    return [t for t in _WORD_RE.findall(text.lower()) if len(t) > 1 and t not in _STOPWORDS]


class InMemoryVectorStore(VectorStore):
    """In-memory dense (cosine) + sparse (BM25Okapi) store for fast CI, unit tests, and demos."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._documents: dict[str, DocumentSummary] = {}
        self._chunks: dict[str, Chunk] = {}
        self._vectors: dict[str, np.ndarray] = {}
        self._tokens: dict[str, list[str]] = {}
        self._fail_dense: bool = False
        self._fail_sparse: bool = False
        self._healthy: bool = True

    async def initialize(self) -> None:
        self._healthy = True

    async def close(self) -> None:
        return None

    def set_fault_injection(
        self,
        *,
        healthy: bool = True,
        fail_dense: bool = False,
        fail_sparse: bool = False,
    ) -> None:
        """Test helper to simulate storage outages and verify graceful degradation."""
        self._healthy = healthy
        self._fail_dense = fail_dense
        self._fail_sparse = fail_sparse

    async def upsert_document(self, doc: ParsedDocument, chunks: list[Chunk]) -> int:
        if not self._healthy:
            raise StorageError("InMemoryVectorStore is unavailable")
        doc_id = stable_doc_id(doc.source)
        await self.delete_document(doc_id)

        for chunk in chunks:
            if chunk.embedding is None:
                raise StorageError(f"Chunk {chunk.chunk_id} is missing an embedding")
            vec = np.asarray(chunk.embedding, dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec = vec / norm
            self._chunks[chunk.chunk_id] = chunk.model_copy(update={"embedding": None})
            self._vectors[chunk.chunk_id] = vec
            indexed_text = f"{chunk.title} {chunk.section} {chunk.content}"
            self._tokens[chunk.chunk_id] = _tokenize(indexed_text)

        self._documents[doc_id] = DocumentSummary(
            doc_id=doc_id,
            source=doc.source,
            title=doc.title,
            doc_type=doc.doc_type,
            chunk_count=len(chunks),
            created_at=datetime.now(timezone.utc),
        )
        return len(chunks)

    async def delete_document(self, doc_id: str) -> None:
        to_delete = [cid for cid, c in self._chunks.items() if c.doc_id == doc_id]
        for cid in to_delete:
            self._chunks.pop(cid, None)
            self._vectors.pop(cid, None)
            self._tokens.pop(cid, None)
        self._documents.pop(doc_id, None)

    async def dense_search(
        self,
        query_embedding: list[float],
        top_k: int,
        source_filter: str | None = None,
    ) -> list[tuple[Chunk, float]]:
        if not self._healthy or self._fail_dense:
            raise StorageError("Dense vector search unavailable")
        if not self._chunks:
            return []

        q = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 0:
            q = q / q_norm

        scored: list[tuple[Chunk, float]] = []
        for cid, chunk in self._chunks.items():
            if source_filter and chunk.source != source_filter:
                continue
            score = float(np.dot(self._vectors[cid], q))
            scored.append((chunk, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    async def sparse_search(
        self,
        query_text: str,
        top_k: int,
        source_filter: str | None = None,
    ) -> list[tuple[Chunk, float]]:
        if not self._healthy or self._fail_sparse:
            raise StorageError("Sparse keyword search unavailable")

        q_tokens = _tokenize(query_text)
        if not q_tokens or not self._chunks:
            return []

        candidates = [
            cid
            for cid, c in self._chunks.items()
            if not source_filter or c.source == source_filter
        ]
        if not candidates:
            return []

        n_docs = len(candidates)
        doc_freqs: Counter[str] = Counter()
        lengths: dict[str, int] = {}
        term_counts: dict[str, Counter[str]] = {}

        for cid in candidates:
            toks = self._tokens[cid]
            lengths[cid] = len(toks)
            counts = Counter(toks)
            term_counts[cid] = counts
            for term in set(q_tokens):
                if counts.get(term, 0) > 0:
                    doc_freqs[term] += 1

        avgdl = sum(lengths.values()) / max(n_docs, 1)
        scored: list[tuple[Chunk, float]] = []

        for cid in candidates:
            dl = lengths[cid]
            counts = term_counts[cid]
            score = 0.0
            for term in q_tokens:
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                df = doc_freqs[term]
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / max(avgdl, 1.0))
                score += idf * (tf * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scored.append((self._chunks[cid], score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    async def get_chunks_by_ids(self, chunk_ids: list[str]) -> dict[str, Chunk]:
        return {cid: self._chunks[cid] for cid in chunk_ids if cid in self._chunks}

    async def list_documents(self) -> list[DocumentSummary]:
        return sorted(self._documents.values(), key=lambda d: d.created_at, reverse=True)

    async def stats(self) -> tuple[int, int]:
        return len(self._documents), len(self._chunks)

    async def health_check(self) -> ComponentHealth:
        start = time.perf_counter()
        elapsed = (time.perf_counter() - start) * 1000.0
        if not self._healthy:
            return ComponentHealth(
                status="unhealthy", latency_ms=round(elapsed, 2), detail="fault injected"
            )
        return ComponentHealth(status="healthy", latency_ms=round(elapsed, 2))
