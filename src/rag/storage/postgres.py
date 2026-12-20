from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Any

import psycopg
from pgvector.psycopg import register_vector_async
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from rag.ingestion.chunker import stable_doc_id
from rag.models import Chunk, ComponentHealth, DocumentSummary, ParsedDocument
from rag.storage.base import StorageError, VectorStore

logger = logging.getLogger(__name__)
_PGVECTOR_HNSW_MAX_DIMS = 2000

_TSQUERY_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "of", "on", "or", "should",
    "that", "the", "this", "to", "what", "when", "where", "which", "who", "why", "with",
}


def build_or_tsquery(query_text: str) -> str:
    """Build a Postgres OR-tsquery from significant tokens for natural-language recall."""
    tokens = [
        t.lower()
        for t in _TSQUERY_TOKEN_RE.findall(query_text)
        if len(t) > 1 and t.lower() not in _STOPWORDS
    ]
    if not tokens:
        tokens = [t.lower() for t in _TSQUERY_TOKEN_RE.findall(query_text) if t]
    deduped = list(dict.fromkeys(tokens))[:24]
    return " | ".join(deduped)


class PostgresVectorStore(VectorStore):
    """PostgreSQL + pgvector (HNSW dense) + tsvector (GIN keyword) unified store."""

    def __init__(
        self,
        database_url: str,
        embedding_dimensions: int = 384,
        min_size: int = 2,
        max_size: int = 10,
        timeout: float = 5.0,
    ) -> None:
        self.database_url = database_url
        self.embedding_dimensions = embedding_dimensions
        self.min_size = min_size
        self.max_size = max_size
        self.timeout = timeout
        self._pool: AsyncConnectionPool | None = None
        self._init_lock = asyncio.Lock()

    async def _configure_connection(self, conn: Any) -> None:
        await register_vector_async(conn)

    async def initialize(self) -> None:
        async with self._init_lock:
            if self._pool is not None:
                return
            pool: AsyncConnectionPool | None = None
            try:
                # Bootstrap the pgvector extension before opening the pool so register_vector_async
                # finds the `vector` type on a brand-new database.
                async with await psycopg.AsyncConnection.connect(
                    self.database_url, autocommit=True, connect_timeout=int(max(self.timeout, 1))
                ) as bootstrap_conn:
                    await bootstrap_conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")

                pool = AsyncConnectionPool(
                    conninfo=self.database_url,
                    min_size=self.min_size,
                    max_size=self.max_size,
                    timeout=self.timeout,
                    open=False,
                    configure=self._configure_connection,
                )
                await pool.open(wait=True, timeout=self.timeout)

                async with pool.connection() as conn:
                    await conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS documents (
                            doc_id TEXT PRIMARY KEY,
                            source TEXT UNIQUE NOT NULL,
                            title TEXT NOT NULL,
                            doc_type TEXT NOT NULL,
                            metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                        );
                        """
                    )
                    await conn.execute(
                        f"""
                        CREATE TABLE IF NOT EXISTS chunks (
                            chunk_id TEXT PRIMARY KEY,
                            doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                            source TEXT NOT NULL,
                            title TEXT NOT NULL,
                            section TEXT NOT NULL,
                            page INTEGER,
                            chunk_index INTEGER NOT NULL,
                            content TEXT NOT NULL,
                            content_hash TEXT NOT NULL,
                            metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                            embedding vector({self.embedding_dimensions}) NOT NULL,
                            tsv tsvector GENERATED ALWAYS AS (
                                setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
                                setweight(to_tsvector('english', coalesce(section, '')), 'B') ||
                                setweight(to_tsvector('english', coalesce(content, '')), 'C')
                            ) STORED
                        );
                        """
                    )
                    await conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks (doc_id);"
                    )
                    await conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks (source);"
                    )
                    await conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON chunks USING GIN (tsv);"
                    )
                    if self.embedding_dimensions <= _PGVECTOR_HNSW_MAX_DIMS:
                        await conn.execute(
                            """
                            CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
                            ON chunks USING hnsw (embedding vector_cosine_ops)
                            WITH (m = 16, ef_construction = 64);
                            """
                        )
                    else:
                        logger.warning(
                            "skipping_hnsw_index_dimensions_exceed_2000",
                            extra={"embedding_dimensions": self.embedding_dimensions},
                        )
                    await conn.commit()
                self._pool = pool
            except BaseException as exc:
                if pool is not None:
                    await asyncio.shield(pool.close())
                self._pool = None
                if isinstance(exc, Exception):
                    raise StorageError(f"Failed to initialize PostgresVectorStore: {exc}") from exc
                raise

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def _ensure_pool(self) -> AsyncConnectionPool:
        if self._pool is None:
            await self.initialize()
        if self._pool is None:
            raise StorageError("PostgresVectorStore is not initialized")
        return self._pool

    async def upsert_document(self, doc: ParsedDocument, chunks: list[Chunk]) -> int:
        pool = await self._ensure_pool()
        doc_id = stable_doc_id(doc.source)
        try:
            async with pool.connection() as conn:
                await conn.execute(
                    """
                    INSERT INTO documents (doc_id, source, title, doc_type, metadata, updated_at)
                    VALUES (%s, %s, %s, %s, %s::jsonb, NOW())
                    ON CONFLICT (doc_id) DO UPDATE SET
                        title = EXCLUDED.title,
                        doc_type = EXCLUDED.doc_type,
                        metadata = EXCLUDED.metadata,
                        updated_at = NOW();
                    """,
                    (doc_id, doc.source, doc.title, doc.doc_type, json.dumps(doc.metadata)),
                )
                await conn.execute("DELETE FROM chunks WHERE doc_id = %s;", (doc_id,))

                for chunk in chunks:
                    if chunk.embedding is None:
                        raise StorageError(f"Chunk {chunk.chunk_id} is missing an embedding vector")
                    await conn.execute(
                        """
                        INSERT INTO chunks (
                            chunk_id, doc_id, source, title, section, page,
                            chunk_index, content, content_hash, metadata, embedding
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector);
                        """,
                        (
                            chunk.chunk_id,
                            chunk.doc_id,
                            chunk.source,
                            chunk.title,
                            chunk.section,
                            chunk.page,
                            chunk.chunk_index,
                            chunk.content,
                            chunk.content_hash,
                            json.dumps(chunk.metadata),
                            chunk.embedding,
                        ),
                    )
                await conn.commit()
            return len(chunks)
        except StorageError:
            raise
        except Exception as exc:
            raise StorageError(f"Failed to upsert document '{doc.source}': {exc}") from exc

    async def delete_document(self, doc_id: str) -> None:
        pool = await self._ensure_pool()
        try:
            async with pool.connection() as conn:
                await conn.execute("DELETE FROM documents WHERE doc_id = %s;", (doc_id,))
                await conn.commit()
        except Exception as exc:
            raise StorageError(f"Failed to delete document '{doc_id}': {exc}") from exc

    @staticmethod
    def _row_to_chunk(row: dict[str, Any]) -> Chunk:
        meta = row.get("metadata") or {}
        if isinstance(meta, str):
            meta = json.loads(meta)
        return Chunk(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            source=row["source"],
            title=row["title"],
            section=row["section"],
            page=row["page"],
            chunk_index=row["chunk_index"],
            content=row["content"],
            content_hash=row["content_hash"],
            metadata=meta,
        )

    async def dense_search(
        self,
        query_embedding: list[float],
        top_k: int,
        source_filter: str | None = None,
    ) -> list[tuple[Chunk, float]]:
        pool = await self._ensure_pool()
        try:
            async with pool.connection() as conn:
                async with conn.cursor(row_factory=dict_row) as cur:
                    if source_filter:
                        await cur.execute(
                            """
                            SELECT chunk_id, doc_id, source, title, section, page,
                                   chunk_index, content, content_hash, metadata,
                                   1 - (embedding <=> %s::vector) AS score
                            FROM chunks
                            WHERE source = %s
                            ORDER BY embedding <=> %s::vector ASC
                            LIMIT %s;
                            """,
                            (query_embedding, source_filter, query_embedding, top_k),
                        )
                    else:
                        await cur.execute(
                            """
                            SELECT chunk_id, doc_id, source, title, section, page,
                                   chunk_index, content, content_hash, metadata,
                                   1 - (embedding <=> %s::vector) AS score
                            FROM chunks
                            ORDER BY embedding <=> %s::vector ASC
                            LIMIT %s;
                            """,
                            (query_embedding, query_embedding, top_k),
                        )
                    rows = await cur.fetchall()
            return [(self._row_to_chunk(r), float(r["score"])) for r in rows]
        except Exception as exc:
            raise StorageError(f"Postgres dense search failed: {exc}") from exc

    async def sparse_search(
        self,
        query_text: str,
        top_k: int,
        source_filter: str | None = None,
    ) -> list[tuple[Chunk, float]]:
        pool = await self._ensure_pool()
        or_query = build_or_tsquery(query_text)
        if not or_query:
            return []

        try:
            async with pool.connection() as conn:
                async with conn.cursor(row_factory=dict_row) as cur:
                    if source_filter:
                        await cur.execute(
                            """
                            WITH q AS (SELECT to_tsquery('english', %s) AS tsq)
                            SELECT c.chunk_id, c.doc_id, c.source, c.title, c.section, c.page,
                                   c.chunk_index, c.content, c.content_hash, c.metadata,
                                   ts_rank_cd(c.tsv, q.tsq, 32) AS score
                            FROM chunks c, q
                            WHERE c.source = %s AND c.tsv @@ q.tsq
                            ORDER BY score DESC
                            LIMIT %s;
                            """,
                            (or_query, source_filter, top_k),
                        )
                    else:
                        await cur.execute(
                            """
                            WITH q AS (SELECT to_tsquery('english', %s) AS tsq)
                            SELECT c.chunk_id, c.doc_id, c.source, c.title, c.section, c.page,
                                   c.chunk_index, c.content, c.content_hash, c.metadata,
                                   ts_rank_cd(c.tsv, q.tsq, 32) AS score
                            FROM chunks c, q
                            WHERE c.tsv @@ q.tsq
                            ORDER BY score DESC
                            LIMIT %s;
                            """,
                            (or_query, top_k),
                        )
                    rows = await cur.fetchall()
            return [(self._row_to_chunk(r), float(r["score"])) for r in rows]
        except Exception as exc:
            raise StorageError(f"Postgres sparse search failed: {exc}") from exc

    async def get_chunks_by_ids(self, chunk_ids: list[str]) -> dict[str, Chunk]:
        if not chunk_ids:
            return {}
        pool = await self._ensure_pool()
        try:
            async with pool.connection() as conn:
                async with conn.cursor(row_factory=dict_row) as cur:
                    await cur.execute(
                        """
                        SELECT chunk_id, doc_id, source, title, section, page,
                               chunk_index, content, content_hash, metadata
                        FROM chunks
                        WHERE chunk_id = ANY(%s);
                        """,
                        (chunk_ids,),
                    )
                    rows = await cur.fetchall()
            return {r["chunk_id"]: self._row_to_chunk(r) for r in rows}
        except Exception as exc:
            raise StorageError(f"Failed to fetch chunks by IDs: {exc}") from exc

    async def list_documents(self) -> list[DocumentSummary]:
        pool = await self._ensure_pool()
        try:
            async with pool.connection() as conn:
                async with conn.cursor(row_factory=dict_row) as cur:
                    await cur.execute(
                        """
                        SELECT d.doc_id, d.source, d.title, d.doc_type, d.created_at,
                               COUNT(c.chunk_id) AS chunk_count
                        FROM documents d
                        LEFT JOIN chunks c ON c.doc_id = d.doc_id
                        GROUP BY d.doc_id
                        ORDER BY d.updated_at DESC;
                        """
                    )
                    rows = await cur.fetchall()
            return [
                DocumentSummary(
                    doc_id=r["doc_id"],
                    source=r["source"],
                    title=r["title"],
                    doc_type=r["doc_type"],
                    chunk_count=int(r["chunk_count"]),
                    created_at=r["created_at"],
                )
                for r in rows
            ]
        except Exception as exc:
            raise StorageError(f"Failed to list documents: {exc}") from exc

    async def stats(self) -> tuple[int, int]:
        pool = await self._ensure_pool()
        try:
            async with pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute(
                        "SELECT (SELECT COUNT(*) FROM documents), (SELECT COUNT(*) FROM chunks);"
                    )
                    row = await cur.fetchone()
                    return (int(row[0]), int(row[1])) if row else (0, 0)
        except Exception as exc:
            raise StorageError(f"Failed to fetch stats: {exc}") from exc

    async def health_check(self) -> ComponentHealth:
        start = time.perf_counter()
        try:
            pool = await self._ensure_pool()
            async with pool.connection(timeout=min(self.timeout, 2.0)) as conn:
                await conn.execute("SELECT 1;")
            elapsed = (time.perf_counter() - start) * 1000.0
            return ComponentHealth(status="healthy", latency_ms=round(elapsed, 2))
        except Exception as exc:
            elapsed = (time.perf_counter() - start) * 1000.0
            return ComponentHealth(
                status="unhealthy",
                latency_ms=round(elapsed, 2),
                detail=str(exc),
            )
