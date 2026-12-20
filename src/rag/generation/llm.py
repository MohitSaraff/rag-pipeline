from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

from rag.config import Settings
from rag.generation.citations import build_context_block
from rag.models import RetrievedChunk, TokenUsage

SYSTEM_PROMPT = """You are a grounded internal documentation assistant.
Answer the user's question using ONLY the provided numbered context excerpts.
Rules:
1. Cite every factual claim inline using the source number in brackets, e.g. [1] or [1][2].
2. Never invent information, numbers, flags, or citations not present in the context.
3. If the context does not contain enough information to answer, state that clearly and refuse to speculate.
4. Keep answers concise, accurate, and directly structured."""

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-\.]*")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "of", "on", "or", "should",
    "that", "the", "this", "to", "what", "when", "where", "which", "who", "why", "with",
}


class LLMError(RuntimeError):
    """Raised when an LLM backend fails."""


@dataclass
class GenerationResult:
    answer: str
    usage: TokenUsage


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _compute_cost(prompt_tokens: int, completion_tokens: int, settings: Settings) -> float:
    cost = (
        (prompt_tokens / 1_000_000.0) * settings.llm_prompt_cost_per_1m
        + (completion_tokens / 1_000_000.0) * settings.llm_completion_cost_per_1m
    )
    return round(cost, 8)


class LLMProvider(ABC):
    name: str

    @abstractmethod
    async def generate(self, query: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        raise NotImplementedError

    @abstractmethod
    async def stream(
        self, query: str, chunks: list[RetrievedChunk]
    ) -> AsyncIterator[tuple[str, TokenUsage | None]]:
        raise NotImplementedError
        yield  # pragma: no cover


class ExtractiveLLMProvider(LLMProvider):
    """Deterministic extractive grounded synthesizer for offline CI evals and LLM fallback.

    Selects the highest-overlap sentences from top reranked chunks and attaches verified
    inline citations [n] without external network calls.
    """

    name = "extractive"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _synthesize(self, query: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        q_tokens = {
            t
            for t in _TOKEN_RE.findall(query.lower())
            if len(t) > 1 and t not in _STOPWORDS
        }
        scored_sentences: list[tuple[float, int, str]] = []
        seen_norm: set[str] = set()

        for idx, item in enumerate(chunks, start=1):
            raw_sentences = [
                s.strip(" -*\t")
                for s in _SENTENCE_SPLIT_RE.split(item.chunk.content)
                if len(s.strip()) >= 20
            ]
            for sent in raw_sentences:
                norm = re.sub(r"\s+", " ", sent.lower())
                if norm in seen_norm:
                    continue
                seen_norm.add(norm)
                s_tokens = set(_TOKEN_RE.findall(norm))
                overlap = len(q_tokens & s_tokens) / max(len(q_tokens), 1)
                # Boost sentences containing concrete figures, flags, or error codes
                specificity = 0.12 if re.search(r"\b[A-Z_]{3,}\b|\d+", sent) else 0.0
                score = 0.65 * overlap + 0.25 * item.rerank_score + specificity
                scored_sentences.append((score, idx, sent.rstrip(".")))

        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        if scored_sentences:
            top_score = scored_sentences[0][0]
            selected = [
                s for s in scored_sentences if s[0] >= max(0.25, top_score * 0.6)
            ][:3]
            if not selected:
                selected = scored_sentences[:1]
        else:
            selected = []
        if not selected and chunks:
            first_snippet = chunks[0].chunk.content.strip().split("\n")[0][:240]
            selected = [(chunks[0].rerank_score, 1, first_snippet.rstrip("."))]

        answer_parts = [f"{sent} [{idx}]." for _, idx, sent in selected]
        answer = " ".join(answer_parts)

        context_text = build_context_block(chunks)
        prompt_tokens = _estimate_tokens(SYSTEM_PROMPT + query + context_text)
        completion_tokens = _estimate_tokens(answer)
        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            estimated_cost_usd=0.0,
        )
        return GenerationResult(answer=answer, usage=usage)

    async def generate(self, query: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        return self._synthesize(query, chunks)

    async def stream(
        self, query: str, chunks: list[RetrievedChunk]
    ) -> AsyncIterator[tuple[str, TokenUsage | None]]:
        result = self._synthesize(query, chunks)
        words = result.answer.split(" ")
        for i, word in enumerate(words):
            piece = word if i == 0 else f" {word}"
            yield piece, None
        yield "", result.usage


class OpenAILLMProvider(LLMProvider):
    """OpenAI-compatible chat completions client with streaming SSE support."""

    name = "openai"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        if not settings.openai_api_key:
            raise LLMError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        self.api_key = settings.openai_api_key
        self.base_url = settings.openai_base_url.rstrip("/")

    def _build_messages(self, query: str, chunks: list[RetrievedChunk]) -> list[dict[str, str]]:
        context = build_context_block(chunks)
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer with inline citations [n]:",
            },
        ]

    async def generate(self, query: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        messages = self._build_messages(query, chunks)
        payload = {
            "model": self.settings.llm_model,
            "temperature": self.settings.llm_temperature,
            "max_tokens": self.settings.llm_max_tokens,
            "messages": messages,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
                resp = await client.post(
                    f"{self.base_url}/chat/completions", json=payload, headers=headers
                )
                resp.raise_for_status()
                body = resp.json()
        except Exception as exc:
            raise LLMError(f"OpenAI chat completion failed: {exc}") from exc

        answer = body["choices"][0]["message"]["content"].strip()
        raw_usage = body.get("usage") or {}
        prompt_tokens = int(raw_usage.get("prompt_tokens") or _estimate_tokens(str(messages)))
        completion_tokens = int(raw_usage.get("completion_tokens") or _estimate_tokens(answer))
        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            estimated_cost_usd=_compute_cost(prompt_tokens, completion_tokens, self.settings),
        )
        return GenerationResult(answer=answer, usage=usage)

    async def stream(
        self, query: str, chunks: list[RetrievedChunk]
    ) -> AsyncIterator[tuple[str, TokenUsage | None]]:
        messages = self._build_messages(query, chunks)
        payload = {
            "model": self.settings.llm_model,
            "temperature": self.settings.llm_temperature,
            "max_tokens": self.settings.llm_max_tokens,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        prompt_tokens = _estimate_tokens(str(messages))
        completion_chars = 0
        final_usage: TokenUsage | None = None

        try:
            async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
                async with client.stream(
                    "POST", f"{self.base_url}/chat/completions", json=payload, headers=headers
                ) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data_str = line[len("data:") :].strip()
                        if data_str == "[DONE]":
                            break
                        event = json.loads(data_str)
                        if event.get("usage"):
                            u = event["usage"]
                            pt = int(u.get("prompt_tokens", prompt_tokens))
                            ct = int(u.get("completion_tokens", max(1, completion_chars // 4)))
                            final_usage = TokenUsage(
                                prompt_tokens=pt,
                                completion_tokens=ct,
                                total_tokens=pt + ct,
                                estimated_cost_usd=_compute_cost(pt, ct, self.settings),
                            )
                        choices = event.get("choices") or []
                        if choices:
                            delta = choices[0].get("delta", {}).get("content")
                            if delta:
                                completion_chars += len(delta)
                                yield delta, None
        except Exception as exc:
            raise LLMError(f"OpenAI streaming completion failed: {exc}") from exc

        if final_usage is None:
            ct = max(1, completion_chars // 4)
            final_usage = TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=ct,
                total_tokens=prompt_tokens + ct,
                estimated_cost_usd=_compute_cost(prompt_tokens, ct, self.settings),
            )
        yield "", final_usage


def build_llm_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "openai" and settings.openai_api_key:
        return OpenAILLMProvider(settings)
    return ExtractiveLLMProvider(settings)
