from __future__ import annotations

import re

from rag.models import Citation, RetrievedChunk

_CITATION_RE = re.compile(r"\[(\d+)\]")


def build_context_block(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with numbered source headers for grounded LLM prompting."""
    blocks: list[str] = []
    for idx, item in enumerate(chunks, start=1):
        c = item.chunk
        page_str = f" | Page {c.page}" if c.page is not None else ""
        header = f"[{idx}] Source: {c.source} | Title: {c.title} | Section: {c.section}{page_str}"
        blocks.append(f"{header}\n{c.content}")
    return "\n\n---\n\n".join(blocks)


def _make_snippet(text: str, max_len: int = 240) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 1].rsplit(" ", 1)[0] + "…"


def verify_and_extract_citations(
    answer: str,
    chunks: list[RetrievedChunk],
) -> tuple[str, list[Citation], list[str]]:
    """Verify every inline [n] marker against retrieved chunks and return structured Citations.

    Any out-of-range citation index (e.g. [9] when only 5 chunks were retrieved) is removed
    from the answer text and logged as a warning.
    """
    warnings: list[str] = []
    max_idx = len(chunks)
    referenced: list[int] = []
    invalid: list[int] = []

    for match in _CITATION_RE.finditer(answer):
        num = int(match.group(1))
        if 1 <= num <= max_idx:
            if num not in referenced:
                referenced.append(num)
        else:
            if num not in invalid:
                invalid.append(num)

    cleaned_answer = answer
    if invalid:
        warnings.append(f"stripped_invalid_citations:{invalid}")
        for num in invalid:
            cleaned_answer = re.sub(rf"\s*\[{num}\]", "", cleaned_answer)

    citations: list[Citation] = []
    for idx in referenced:
        item = chunks[idx - 1]
        c = item.chunk
        citations.append(
            Citation(
                index=idx,
                chunk_id=c.chunk_id,
                source=c.source,
                title=c.title,
                section=c.section,
                page=c.page,
                score=round(item.rerank_score or item.rrf_score, 4),
                snippet=_make_snippet(c.content),
            )
        )

    return cleaned_answer.strip(), citations, warnings
