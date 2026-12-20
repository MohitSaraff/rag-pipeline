from rag.config import Settings
from rag.storage.base import StorageError, VectorStore
from rag.storage.memory import InMemoryVectorStore
from rag.storage.postgres import PostgresVectorStore


def build_vector_store(settings: Settings) -> VectorStore:
    if settings.storage_backend == "memory":
        return InMemoryVectorStore()
    return PostgresVectorStore(
        database_url=settings.database_url,
        embedding_dimensions=settings.effective_embedding_dimensions(),
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
        timeout=settings.db_timeout_seconds,
    )


__all__ = [
    "InMemoryVectorStore",
    "PostgresVectorStore",
    "StorageError",
    "VectorStore",
    "build_vector_store",
]
