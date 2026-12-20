from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod

import httpx
import numpy as np

from rag.config import Settings

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-\.]*")


class EmbeddingError(RuntimeError):
    """Raised when an embedding provider fails."""


class EmbeddingProvider(ABC):
    name: str
    dimensions: int

    @abstractmethod
    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    @abstractmethod
    async def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError


class DeterministicEmbeddingProvider(EmbeddingProvider):
    """Fast, offline, deterministic feature-hashing embedder over word/bigram/char n-grams.

    Produces L2-normalized dense vectors with consistent cosine geometry for CI, tests,
    and air-gapped local development without downloading model weights or calling APIs.
    """

    name = "deterministic"

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def _encode_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dimensions, dtype=np.float32)
        lowered = text.lower()
        tokens = _TOKEN_RE.findall(lowered)
        if not tokens:
            return vec.tolist()

        features: list[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 2.0))
            if len(tok) >= 4:
                padded = f"<{tok}>"
                for n in (3, 4):
                    for i in range(len(padded) - n + 1):
                        features.append((f"c{n}:{padded[i : i + n]}", 0.5))

        for a, b in zip(tokens, tokens[1:], strict=False):
            features.append((f"bg:{a}_{b}", 1.5))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimensions
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0.0 and not math.isnan(norm):
            vec /= norm
        return vec.tolist()

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._encode_one(text)


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """OpenAI-compatible embeddings API client (supports OpenAI, Azure, Ollama, or gateway)."""

    name = "openai"

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        dimensions: int = 1536,
        base_url: str = "https://api.openai.com/v1",
        batch_size: int = 32,
        timeout: float = 20.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.dimensions = dimensions
        self.base_url = base_url.rstrip("/")
        self.batch_size = batch_size
        self.timeout = timeout

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        payload: dict[str, object] = {"model": self.model, "input": texts}
        if self.model.startswith("text-embedding-3"):
            payload["dimensions"] = self.dimensions

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(
                    f"{self.base_url}/embeddings", json=payload, headers=headers
                )
                resp.raise_for_status()
                body = resp.json()
        except Exception as exc:
            raise EmbeddingError(f"OpenAI embedding request failed: {exc}") from exc

        data = sorted(body["data"], key=lambda item: item["index"])
        return [item["embedding"] for item in data]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            vectors.extend(await self._embed_batch(batch))
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        result = await self._embed_batch([text])
        return result[0]


class LocalFastEmbedProvider(EmbeddingProvider):
    """ONNX-based local embedding provider via `fastembed` (optional extra)."""

    name = "local"

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", dimensions: int = 384) -> None:
        try:
            from fastembed import TextEmbedding  # type: ignore[import-not-found]
        except ImportError as exc:
            raise EmbeddingError(
                "fastembed is not installed. Install with `pip install -e '.[local-models]'`."
            ) from exc
        self._model = TextEmbedding(model_name=model)
        self.dimensions = dimensions

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self._model.embed(texts)]

    async def embed_query(self, text: str) -> list[float]:
        return next(self._model.query_embed(text)).tolist()


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    dims = settings.effective_embedding_dimensions()
    if settings.embedding_provider == "openai":
        if not settings.openai_api_key:
            return DeterministicEmbeddingProvider(dimensions=dims)
        return OpenAIEmbeddingProvider(
            api_key=settings.openai_api_key,
            model=settings.embedding_model,
            dimensions=dims,
            base_url=settings.openai_base_url,
            batch_size=settings.embedding_batch_size,
        )
    if settings.embedding_provider == "local":
        return LocalFastEmbedProvider(model=settings.embedding_model, dimensions=dims)
    return DeterministicEmbeddingProvider(dimensions=dims)
