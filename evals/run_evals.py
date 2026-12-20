#!/usr/bin/env python3
"""Evaluation harness for the production RAG pipeline.

Measures:
- Retrieval Recall@3, Recall@5, and MRR across dense-only, sparse-only, and hybrid+rerank
- Answer Faithfulness (claim grounding ratio against retrieved chunks)
- Answer Fact Coverage (expected keyword recall in generated answer)
- Citation Precision (fraction of inline citations pointing to the expected source)
- Refusal Accuracy (unanswerable rejection + zero false refusals)
- p50 / p95 Latency (ms)

Exits non-zero when --ci is set and any metric falls below threshold.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from rag.config import Settings
from rag.models import QueryRequest
from rag.pipeline import RAGPipeline

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "data" / "corpus"
DATASET_PATH = ROOT / "evals" / "golden_dataset.json"
RESULTS_PATH = ROOT / "evals" / "results" / "latest.json"

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_\-\.]*")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is",
    "it", "of", "on", "or", "that", "the", "this", "to", "with", "must", "can",
}


def _content_tokens(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall(text.lower()) if len(t) > 2 and t not in _STOPWORDS}


def compute_faithfulness(answer: str, cited_snippets: list[str]) -> float:
    """Measure fraction of answer content tokens grounded in the cited retrieved chunks."""
    cleaned_answer = re.sub(r"\[\d+\]", "", answer)
    ans_tokens = _content_tokens(cleaned_answer)
    if not ans_tokens:
        return 0.0
    ctx_tokens: set[str] = set()
    for snip in cited_snippets:
        ctx_tokens |= _content_tokens(snip)
    if not ctx_tokens:
        return 0.0
    grounded = ans_tokens & ctx_tokens
    return len(grounded) / len(ans_tokens)


async def evaluate_retrieval_mode(
    pipeline: RAGPipeline,
    cases: list[dict[str, Any]],
    mode: str,
    use_rerank: bool,
) -> dict[str, float]:
    answerable = [c for c in cases if not c["should_refuse"]]
    hits_at_3 = 0
    hits_at_5 = 0
    mrr_sum = 0.0
    latencies: list[float] = []

    for case in answerable:
        t0 = time.perf_counter()
        ret = await pipeline.retriever.retrieve(case["query"], retrieval_mode=mode)
        candidates = ret.candidates
        if use_rerank and candidates:
            candidates = await pipeline.reranker.rerank(case["query"], candidates, top_k=5)
        else:
            candidates = candidates[:5]
        latencies.append((time.perf_counter() - t0) * 1000.0)

        expected = case["expected_source"]
        sources = [c.chunk.source for c in candidates]
        if expected in sources[:3]:
            hits_at_3 += 1
        if expected in sources[:5]:
            hits_at_5 += 1
        for rank, src in enumerate(sources, start=1):
            if src == expected:
                mrr_sum += 1.0 / rank
                break

    n = max(len(answerable), 1)
    lat_sorted = sorted(latencies)
    p50 = statistics.median(lat_sorted) if lat_sorted else 0.0
    p95 = lat_sorted[int(0.95 * (len(lat_sorted) - 1))] if lat_sorted else 0.0
    return {
        "recall_at_3": round(hits_at_3 / n, 4),
        "recall_at_5": round(hits_at_5 / n, 4),
        "mrr": round(mrr_sum / n, 4),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
    }


async def run_evals(storage_backend: str = "memory") -> dict[str, Any]:
    settings = Settings(
        storage_backend=storage_backend,
        embedding_provider="deterministic",
        reranker_provider="lexical",
        llm_provider="extractive",
        otel_enabled=False,
        rate_limit_enabled=False,
    )
    pipeline = RAGPipeline(settings)
    await pipeline.initialize()

    try:
        corpus_files = sorted(CORPUS_DIR.iterdir())
        ingested = []
        for path in corpus_files:
            if path.is_file():
                res = await pipeline.ingest_file(path)
                ingested.append({"source": res.source, "chunks": res.chunks_indexed})

        cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

        # 1. Retrieval ablation study
        ablation = {
            "dense_only": await evaluate_retrieval_mode(pipeline, cases, "dense", use_rerank=False),
            "sparse_only": await evaluate_retrieval_mode(pipeline, cases, "sparse", use_rerank=False),
            "hybrid_rrf": await evaluate_retrieval_mode(pipeline, cases, "hybrid", use_rerank=False),
            "hybrid_rrf_rerank": await evaluate_retrieval_mode(pipeline, cases, "hybrid", use_rerank=True),
        }

        # 2. End-to-end generation, citation, faithfulness, and refusal evaluation
        answerable_total = 0
        answerable_answered = 0
        unanswerable_total = 0
        unanswerable_refused = 0
        faithfulness_scores: list[float] = []
        fact_coverage_scores: list[float] = []
        citation_precisions: list[float] = []
        e2e_latencies: list[float] = []
        per_case_results: list[dict[str, Any]] = []

        for case in cases:
            resp = await pipeline.query(QueryRequest(query=case["query"], retrieval_mode="hybrid"))
            e2e_latencies.append(resp.timings.total_ms)

            if case["should_refuse"]:
                unanswerable_total += 1
                if resp.refused:
                    unanswerable_refused += 1
                per_case_results.append(
                    {
                        "id": case["id"],
                        "should_refuse": True,
                        "refused": resp.refused,
                        "confidence": resp.confidence,
                        "pass": resp.refused,
                    }
                )
            else:
                answerable_total += 1
                if not resp.refused:
                    answerable_answered += 1

                # Pull full chunk text from cited chunks (not the 240-char UI snippet)
                chunk_map = await pipeline.store.get_chunks_by_ids(
                    [c.chunk_id for c in resp.citations]
                )
                cited_texts = [
                    chunk_map[c.chunk_id].content if c.chunk_id in chunk_map else c.snippet
                    for c in resp.citations
                ]
                faith = compute_faithfulness(resp.answer, cited_texts) if not resp.refused else 0.0
                faithfulness_scores.append(faith)

                kws = case["expected_keywords"]
                ans_lower = resp.answer.lower()
                matched_kws = [kw for kw in kws if kw.lower() in ans_lower]
                fact_cov = len(matched_kws) / max(len(kws), 1)
                fact_coverage_scores.append(fact_cov)

                if resp.citations:
                    expected_hits = sum(
                        1 for c in resp.citations if c.source == case["expected_source"]
                    )
                    cite_prec = expected_hits / len(resp.citations)
                else:
                    cite_prec = 0.0
                citation_precisions.append(cite_prec)

                per_case_results.append(
                    {
                        "id": case["id"],
                        "should_refuse": False,
                        "refused": resp.refused,
                        "confidence": resp.confidence,
                        "faithfulness": round(faith, 4),
                        "fact_coverage": round(fact_cov, 4),
                        "citation_precision": round(cite_prec, 4),
                        "latency_ms": resp.timings.total_ms,
                    }
                )

        e2e_sorted = sorted(e2e_latencies)
        summary = {
            "corpus_documents": len(ingested),
            "corpus_chunks": sum(d["chunks"] for d in ingested),
            "dataset_size": len(cases),
            "ablation": ablation,
            "end_to_end": {
                "recall_at_5": ablation["hybrid_rrf_rerank"]["recall_at_5"],
                "recall_at_3": ablation["hybrid_rrf_rerank"]["recall_at_3"],
                "mrr": ablation["hybrid_rrf_rerank"]["mrr"],
                "answer_faithfulness": round(statistics.mean(faithfulness_scores), 4),
                "fact_coverage": round(statistics.mean(fact_coverage_scores), 4),
                "citation_precision": round(statistics.mean(citation_precisions), 4),
                "refusal_accuracy": round(unanswerable_refused / max(unanswerable_total, 1), 4),
                "answerable_completion_rate": round(
                    answerable_answered / max(answerable_total, 1), 4
                ),
                "p50_latency_ms": round(statistics.median(e2e_sorted), 2),
                "p95_latency_ms": round(e2e_sorted[int(0.95 * (len(e2e_sorted) - 1))], 2),
            },
            "cases": per_case_results,
        }
        return summary
    finally:
        await pipeline.close()


def print_report(summary: dict[str, Any]) -> None:
    print("\n=== RAG Pipeline Evaluation Report ===")
    print(
        f"Corpus: {summary['corpus_documents']} docs ({summary['corpus_chunks']} chunks) | "
        f"Dataset: {summary['dataset_size']} queries\n"
    )
    print("| Retrieval Strategy | Recall@3 | Recall@5 | MRR | p50 (ms) | p95 (ms) |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, m in summary["ablation"].items():
        print(
            f"| {name} | {m['recall_at_3']:.2%} | {m['recall_at_5']:.2%} | "
            f"{m['mrr']:.3f} | {m['p50_ms']:.2f} | {m['p95_ms']:.2f} |"
        )

    e2e = summary["end_to_end"]
    print("\nEnd-to-End (Hybrid RRF + Rerank):")
    print(f"  Answer Faithfulness       : {e2e['answer_faithfulness']:.2%}")
    print(f"  Fact Coverage             : {e2e['fact_coverage']:.2%}")
    print(f"  Citation Precision        : {e2e['citation_precision']:.2%}")
    print(f"  Refusal Accuracy (OOD)    : {e2e['refusal_accuracy']:.2%}")
    print(f"  Answerable Completion     : {e2e['answerable_completion_rate']:.2%}")
    print(f"  Latency p50 / p95         : {e2e['p50_latency_ms']:.2f}ms / {e2e['p95_latency_ms']:.2f}ms")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RAG evaluation suite.")
    parser.add_argument("--ci", action="store_true", help="Fail with exit code 1 if thresholds fail.")
    parser.add_argument("--storage", default="memory", choices=["memory", "postgres"])
    parser.add_argument("--min-recall", type=float, default=0.85)
    parser.add_argument("--min-faithfulness", type=float, default=0.75)
    parser.add_argument("--min-refusal", type=float, default=0.90)
    args = parser.parse_args()

    summary = asyncio.run(run_evals(storage_backend=args.storage))
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_report(summary)

    if args.ci:
        e2e = summary["end_to_end"]
        failures = []
        if e2e["recall_at_5"] < args.min_recall:
            failures.append(f"recall_at_5 {e2e['recall_at_5']:.2%} < {args.min_recall:.2%}")
        if e2e["answer_faithfulness"] < args.min_faithfulness:
            failures.append(
                f"answer_faithfulness {e2e['answer_faithfulness']:.2%} < {args.min_faithfulness:.2%}"
            )
        if e2e["refusal_accuracy"] < args.min_refusal:
            failures.append(
                f"refusal_accuracy {e2e['refusal_accuracy']:.2%} < {args.min_refusal:.2%}"
            )
        if failures:
            print("\nCI EVAL GATE FAILED:", "; ".join(failures), file=sys.stderr)
            return 1
        print("\nCI EVAL GATE PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
