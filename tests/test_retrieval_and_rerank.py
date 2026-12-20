from __future__ import annotations

import pytest

from rag.models import Chunk, RetrievedChunk
from rag.reranking import LexicalCrossReranker
from rag.retrieval import reciprocal_rank_fusion
from rag.storage.postgres import build_or_tsquery


def _make_chunk(cid: str, title: str, content: str) -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id="doc1",
        source=f"{cid}.md",
        title=title,
        section="Main",
        chunk_index=0,
        content=content,
        content_hash=cid,
    )


def test_rrf_boosts_chunks_present_in_both_lists():
    c1 = _make_chunk("c1", "Doc 1", "General overview text")
    c2 = _make_chunk("c2", "Doc 2", "Exact ERR_RATE_429 rate limit guide")
    c3 = _make_chunk("c3", "Doc 3", "Another document")

    dense = [(c1, 0.90), (c2, 0.85), (c3, 0.70)]
    sparse = [(c2, 4.20), (c3, 2.10)]

    fused = reciprocal_rank_fusion(dense, sparse, rrf_k=60, top_k=3)
    assert fused[0].chunk.chunk_id == "c2"
    assert fused[0].dense_rank == 2
    assert fused[0].sparse_rank == 1
    assert fused[0].rrf_score > fused[1].rrf_score


@pytest.mark.asyncio
async def test_lexical_reranker_ranks_exact_match_above_irrelevant():
    reranker = LexicalCrossReranker()
    relevant = RetrievedChunk(
        chunk=_make_chunk(
            "c1",
            "Rate Limits",
            "When rate limits are exceeded the API returns HTTP 429 with error code ERR_RATE_429.",
        ),
        rrf_score=0.03,
        dense_score=0.6,
    )
    irrelevant = RetrievedChunk(
        chunk=_make_chunk(
            "c2",
            "Cafeteria Menu",
            "Lunch is served from noon to two with pasta and salad options.",
        ),
        rrf_score=0.03,
        dense_score=0.2,
    )
    ranked = await reranker.rerank("What error code is returned for rate limits ERR_RATE_429?", [irrelevant, relevant], top_k=2)
    assert ranked[0].chunk.chunk_id == "c1"
    assert ranked[0].rerank_score > 0.5
    assert ranked[1].rerank_score < 0.18


def test_build_or_tsquery_strips_stopwords_and_punctuation():
    tsq = build_or_tsquery("What is the P99 latency SLA for SEV-1 outages?")
    assert " | " in tsq
    assert "p99" in tsq
    assert "latency" in tsq
    assert "what" not in tsq.split(" | ")
