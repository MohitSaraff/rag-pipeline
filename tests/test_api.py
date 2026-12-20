from __future__ import annotations

from fastapi.testclient import TestClient

from rag.api import create_app
from rag.config import Settings


def _make_client(**overrides) -> TestClient:
    defaults = {
        "storage_backend": "memory",
        "embedding_provider": "deterministic",
        "reranker_provider": "lexical",
        "llm_provider": "extractive",
        "otel_enabled": False,
        "rate_limit_enabled": True,
        "rate_limit_requests": 50,
        "rate_limit_window_seconds": 60,
    }
    defaults.update(overrides)
    app = create_app(Settings(**defaults))
    return TestClient(app)


def test_health_ingest_query_and_metrics_flow():
    with _make_client() as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "healthy"

        # Ingest via multipart file upload
        upload = client.post(
            "/ingest",
            files={
                "file": (
                    "runbook.md",
                    b"# Runbook\n\n## Rollback\n\nRun kubectl argo rollouts undo rag-api to roll back immediately.",
                    "text/markdown",
                )
            },
        )
        assert upload.status_code == 200
        body = upload.json()
        assert body["chunks_indexed"] >= 1
        doc_id = body["doc_id"]

        # List documents
        docs = client.get("/documents")
        assert docs.status_code == 200
        assert len(docs.json()) == 1

        # Grounded query with citations
        q = client.post("/query", json={"query": "How do I roll back rag-api?"})
        assert q.status_code == 200
        data = q.json()
        assert not data["refused"]
        assert "kubectl argo rollouts undo" in data["answer"]
        assert len(data["citations"]) >= 1
        assert data["citations"][0]["source"] == "runbook.md"
        assert data["timings"]["total_ms"] >= 0

        # Out-of-domain query triggers refusal
        ref = client.post("/query", json={"query": "What is the recipe for chocolate soufflé?"})
        assert ref.status_code == 200
        assert ref.json()["refused"] is True
        assert ref.json()["refusal_reason"] in {
            "low_retrieval_confidence",
            "no_matching_documents",
        }

        # SSE streaming endpoint
        with client.stream(
            "POST", "/query/stream", json={"query": "How do I roll back rag-api?", "stream": True}
        ) as sse:
            assert sse.status_code == 200
            raw_stream = "".join(sse.iter_text())
            assert "event: metadata" in raw_stream
            assert "event: token" in raw_stream
            assert "event: citations" in raw_stream
            assert "event: done" in raw_stream

        # Prometheus metrics endpoint
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "rag_queries_total" in metrics.text
        assert "rag_stage_latency_seconds" in metrics.text

        # Delete document
        deleted = client.delete(f"/documents/{doc_id}")
        assert deleted.status_code == 204
        assert client.get("/documents").json() == []


def test_rate_limit_returns_429():
    with _make_client(rate_limit_requests=2, rate_limit_window_seconds=60) as client:
        r1 = client.post("/query", json={"query": "test one"})
        r2 = client.post("/query", json={"query": "test two"})
        r3 = client.post("/query", json={"query": "test three"})
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert r3.status_code == 429
        assert "Retry-After" in r3.headers


def test_health_reports_503_when_vector_store_unhealthy():
    with _make_client() as client:
        client.app.state.pipeline.store.set_fault_injection(healthy=False)
        h = client.get("/health")
        assert h.status_code == 503
        assert h.json()["status"] == "degraded"
        q = client.post("/query", json={"query": "hello"})
        assert q.status_code == 503
