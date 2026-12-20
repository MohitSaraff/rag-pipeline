from __future__ import annotations

from abc import ABC, abstractmethod

from rag.models import Chunk, ComponentHealth, DocumentSummary, ParsedDocument


class StorageError(RuntimeError):
    """Raised when the backing vector/FTS store fails or is unreachable."""


class VectorStore(ABC):
    @abstractmethod
    async def initialize(self) -> None:
        raise NotImplementedError

    @abstractmethod
    async def close(self) -> None:
        raise NotImplementedError

    @abstractmethod
    async def upsert_document(self, doc: ParsedDocument, chunks: list[Chunk]) -> int:
        raise NotImplementedError

    @abstractmethod
    async def delete_document(self, doc_id: str) -> None:
        raise NotImplementedError

    @abstractmethod
    async def dense_search(
        self,
        query_embedding: list[float],
        top_k: int,
        source_filter: str | None = None,
    ) -> list[tuple[Chunk, float]]:
        raise NotImplementedError

    @abstractmethod
    async def sparse_search(
        self,
        query_text: str,
        top_k: int,
        source_filter: str | None = None,
    ) -> list[tuple[Chunk, float]]:
        raise NotImplementedError

    @abstractmethod
    async def get_chunks_by_ids(self, chunk_ids: list[str]) -> dict[str, Chunk]:
        raise NotImplementedError

    @abstractmethod
    async def list_documents(self) -> list[DocumentSummary]:
        raise NotImplementedError

    @abstractmethod
    async def stats(self) -> tuple[int, int]:
        """Return (document_count, chunk_count)."""
        raise NotImplementedError

    @abstractmethod
    async def health_check(self) -> ComponentHealth:
        raise NotImplementedError
