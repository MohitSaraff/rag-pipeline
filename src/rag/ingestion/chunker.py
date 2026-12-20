from __future__ import annotations

import hashlib
import re

from rag.models import Chunk, ParsedDocument


def stable_doc_id(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]


def _split_recursive(text: str, chunk_size: int) -> list[str]:
    """Split text along natural boundaries (paragraphs -> lines -> sentences -> words)."""
    if len(text) <= chunk_size:
        return [text]

    for sep in ("\n\n", "\n", ". ", " "):
        parts = text.split(sep)
        if len(parts) == 1:
            continue

        merged: list[str] = []
        current = ""
        for part in parts:
            piece = part if not current else f"{current}{sep}{part}"
            if len(piece) <= chunk_size:
                current = piece
            else:
                if current:
                    merged.append(current.strip())
                if len(part) > chunk_size:
                    merged.extend(_split_recursive(part, chunk_size))
                    current = ""
                else:
                    current = part
        if current.strip():
            merged.append(current.strip())
        return [m for m in merged if m]

    # Hard fallback for single long unbroken token
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def _apply_overlap(segments: list[str], chunk_overlap: int, chunk_size: int) -> list[str]:
    if chunk_overlap <= 0 or len(segments) <= 1:
        return segments

    overlapped: list[str] = [segments[0]]
    for prev, curr in zip(segments, segments[1:], strict=False):
        tail = prev[-chunk_overlap:].lstrip()
        # Trim to word boundary when possible so overlap doesn't start mid-word
        if len(prev) > chunk_overlap and " " in tail:
            tail = tail.split(" ", 1)[1]
        combined = f"{tail}\n{curr}".strip() if tail else curr
        if len(combined) > chunk_size + chunk_overlap:
            combined = combined[-(chunk_size + chunk_overlap) :]
        overlapped.append(combined)
    return overlapped


def chunk_document(
    doc: ParsedDocument,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
    min_chunk_chars: int = 40,
) -> list[Chunk]:
    """Chunk a ParsedDocument with overlap while preserving source, section, and page metadata."""
    doc_id = stable_doc_id(doc.source)
    chunks: list[Chunk] = []
    chunk_index = 0

    for sec in doc.sections:
        raw_text = re.sub(r"\s+\n", "\n", sec.content).strip()
        if len(raw_text) < min_chunk_chars:
            continue

        base_segments = _split_recursive(raw_text, chunk_size=chunk_size)
        segments = _apply_overlap(base_segments, chunk_overlap=chunk_overlap, chunk_size=chunk_size)

        for seg in segments:
            cleaned = seg.strip()
            if len(cleaned) < min_chunk_chars:
                continue
            content_hash = hashlib.sha256(
                f"{doc_id}:{sec.section}:{sec.page}:{cleaned}".encode()
            ).hexdigest()[:16]
            chunk_id = f"{doc_id}-{chunk_index:04d}-{content_hash[:8]}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    source=doc.source,
                    title=doc.title,
                    section=sec.section,
                    page=sec.page,
                    chunk_index=chunk_index,
                    content=cleaned,
                    content_hash=content_hash,
                    metadata={
                        **doc.metadata,
                        "doc_type": doc.doc_type,
                        "char_count": len(cleaned),
                    },
                )
            )
            chunk_index += 1

    return chunks
