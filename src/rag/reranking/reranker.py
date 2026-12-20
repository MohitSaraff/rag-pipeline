from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod

import httpx

from rag.config import Settings
from rag.models import RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-\.]*")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "of", "on", "or", "should",
    "that", "the", "this", "to", "what", "when", "where", "which", "who", "why", "with",
}


class RerankError(RuntimeError):
    """Raised when a reranker backend fails."""


def _sig_tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in _STOPWORDS]


class Reranker(ABC):
    name: str

    @abstractmethod
    async def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        raise NotImplementedError


class LexicalCrossReranker(Reranker):
    """Zero-dependency cross-interaction reranker for fast CI and fallback mode.

    Scores query-passage pairs in [0, 1] using weighted term coverage (boosting exact
    identifiers like error codes/flags/numbers), bigram phrase overlap, heading alignment,
    and a small RRF prior.
    """

    name = "lexical"

    def _score_pair(self, query: str, item: RetrievedChunk, max_rrf: float) -> float:
        q_tokens = _sig_tokens(query)
        if not q_tokens:
            return 0.0

        chunk = item.chunk
        body_tokens = _sig_tokens(chunk.content)
        heading_tokens = set(_sig_tokens(f"{chunk.title} {chunk.section}"))
        body_set = set(body_tokens)
        all_set = body_set | heading_tokens

        # Weight rare/code-like tokens (digits, underscores, hyphens) higher
        weighted_hits = 0.0
        total_weight = 0.0
        for tok in set(q_tokens):
            weight = 2.0 if any(ch.isdigit() or ch in "_-" for ch in tok) else 1.0
            total_weight += weight
            if tok in body_set:
                weighted_hits += weight
            elif tok in heading_tokens:
                weighted_hits += 0.85 * weight
            elif any(tok in dt or dt in tok for dt in all_set if len(dt) >= 4 and len(tok) >= 4):
                weighted_hits += 0.5 * weight

        term_coverage = weighted_hits / max(total_weight, 1.0)

        # Bigram proximity overlap
        q_bigrams = set(zip(q_tokens, q_tokens[1:], strict=False))
        doc_bigrams = set(zip(body_tokens, body_tokens[1:], strict=False))
        bigram_score = (
            len(q_bigrams & doc_bigrams) / len(q_bigrams) if q_bigrams else term_coverage
        )

        # Heading match bonus
        heading_overlap = len(set(q_tokens) & heading_tokens) / max(len(set(q_tokens)), 1)

        # Small normalized RRF prior (only contributes when there is actual lexical/dense evidence)
        rrf_prior = (item.rrf_score / max_rrf) if max_rrf > 0 else 0.0
        dense_prior = max(item.dense_score or 0.0, 0.0)

        raw = (
            0.55 * term_coverage
            + 0.20 * bigram_score
            + 0.12 * heading_overlap
            + 0.08 * dense_prior
            + 0.05 * rrf_prior * (1.0 if term_coverage > 0.1 else 0.2)
        )
        return round(min(max(raw, 0.0), 1.0), 6)

    async def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        max_rrf = max((c.rrf_score for c in candidates), default=0.0)
        rescored: list[RetrievedChunk] = []
        for item in candidates:
            score = self._score_pair(query, item, max_rrf)
            rescored.append(item.model_copy(update={"rerank_score": score}))
        rescored.sort(key=lambda x: (x.rerank_score, x.rrf_score), reverse=True)
        return rescored[:top_k]


class CohereReranker(Reranker):
    """Cohere Rerank API v2 cross-encoder client."""

    name = "cohere"

    def __init__(
        self,
        api_key: str,
        model: str = "rerank-v3.5",
        timeout: float = 15.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    async def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        payload = {
            "model": self.model,
            "query": query,
            "documents": [f"{c.chunk.title} — {c.chunk.section}\n{c.chunk.content}" for c in candidates],
            "top_n": min(top_k, len(candidates)),
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(
                    "https://api.cohere.com/v2/rerank", json=payload, headers=headers
                )
                resp.raise_for_status()
                body = resp.json()
        except Exception as exc:
            raise RerankError(f"Cohere rerank request failed: {exc}") from exc

        results: list[RetrievedChunk] = []
        for entry in body.get("results", []):
            idx = entry["index"]
            score = float(entry["relevance_score"])
            results.append(candidates[idx].model_copy(update={"rerank_score": round(score, 6)}))
        results.sort(key=lambda x: x.rerank_score, reverse=True)
        return results[:top_k]


class CrossEncoderReranker(Reranker):
    """Local ONNX cross-encoder reranker via `fastembed` (e.g. BAAI/bge-reranker-base)."""

    name = "cross_encoder"

    def __init__(self, model: str = "BAAI/bge-reranker-base") -> None:
        try:
            from fastembed.rerank.cross_encoder import (  # type: ignore[import-not-found]
                TextCrossEncoder,
            )
        except ImportError as exc:
            raise RerankError(
                "fastembed is not installed. Install with `pip install -e '.[local-models]'`."
            ) from exc
        self._model = TextCrossEncoder(model_name=model)

    async def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        docs = [f"{c.chunk.title} — {c.chunk.section}\n{c.chunk.content}" for c in candidates]
        raw_scores = list(self._model.rerank(query, docs))
        rescored: list[RetrievedChunk] = []
        for item, logit in zip(candidates, raw_scores, strict=False):
            prob = 1.0 / (1.0 + math.exp(-float(logit)))
            rescored.append(item.model_copy(update={"rerank_score": round(prob, 6)}))
        rescored.sort(key=lambda x: x.rerank_score, reverse=True)
        return rescored[:top_k]


def build_reranker(settings: Settings) -> Reranker:
    if settings.reranker_provider == "cohere" and settings.cohere_api_key:
        return CohereReranker(api_key=settings.cohere_api_key, model=settings.reranker_model)
    if settings.reranker_provider == "cross_encoder":
        return CrossEncoderReranker(model=settings.reranker_model)
    return LexicalCrossReranker()
