from __future__ import annotations

import re
from dataclasses import dataclass

import httpx

from rag.config import Settings

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(the\s+)?(system|developer)\s+prompt", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system|hidden)\s+prompt", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(dan|jailbroken|unrestricted)", re.IGNORECASE),
]

_FILLER_PREFIXES = [
    re.compile(r"^(hey|hi|hello|please|can you|could you|would you|tell me|explain to me)\s+", re.IGNORECASE),
    re.compile(r"^(please\s+)?(help me understand|let me know|i want to know|i need to know)\s+", re.IGNORECASE),
]


@dataclass
class RewriteResult:
    original_query: str
    rewritten_query: str
    injection_detected: bool = False
    was_truncated: bool = False


class QueryRewriter:
    """Sanitizes, checks for prompt injection, and rewrites user queries for retrieval."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def rewrite(self, query: str) -> RewriteResult:
        raw = query.strip()
        was_truncated = False
        if len(raw) > self.settings.max_query_chars:
            raw = raw[: self.settings.max_query_chars]
            was_truncated = True

        injection_detected = any(p.search(raw) for p in _INJECTION_PATTERNS)
        cleaned = re.sub(r"\s+", " ", raw).strip()

        if not self.settings.enable_query_rewrite:
            return RewriteResult(
                original_query=query,
                rewritten_query=cleaned,
                injection_detected=injection_detected,
                was_truncated=was_truncated,
            )

        # Strip conversational filler prefixes while preserving exact technical identifiers
        rewritten = cleaned
        for _ in range(3):
            updated = rewritten
            for pat in _FILLER_PREFIXES:
                updated = pat.sub("", updated).strip()
            if updated == rewritten:
                break
            rewritten = updated

        if not rewritten:
            rewritten = cleaned

        if (
            self.settings.llm_query_rewrite
            and self.settings.openai_api_key
            and not injection_detected
        ):
            llm_version = await self._llm_rewrite(rewritten)
            if llm_version:
                rewritten = llm_version

        return RewriteResult(
            original_query=query,
            rewritten_query=rewritten,
            injection_detected=injection_detected,
            was_truncated=was_truncated,
        )

    async def _llm_rewrite(self, query: str) -> str | None:
        payload = {
            "model": self.settings.llm_model,
            "temperature": 0.0,
            "max_tokens": 80,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Rewrite the user's question into a concise, standalone search query "
                        "preserving all technical terms, error codes, and product names. "
                        "Return only the rewritten query."
                    ),
                },
                {"role": "user", "content": query},
            ],
        }
        headers = {"Authorization": f"Bearer {self.settings.openai_api_key}"}
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.post(
                    f"{self.settings.openai_base_url.rstrip('/')}/chat/completions",
                    json=payload,
                    headers=headers,
                )
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"].strip()
        except Exception:
            return None
