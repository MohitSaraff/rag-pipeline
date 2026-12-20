from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse

from rag.config import Settings, get_settings
from rag.guardrails import SlidingWindowRateLimiter
from rag.models import (
    DocumentSummary,
    HealthResponse,
    IngestResponse,
    IngestTextRequest,
    QueryRequest,
    QueryResponse,
)
from rag.observability import (
    RAG_RATE_LIMITED_TOTAL,
    configure_logging,
    configure_tracing,
    render_prometheus_metrics,
)
from rag.pipeline import RAGPipeline
from rag.storage import StorageError

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def create_app(
    settings: Settings | None = None,
    pipeline: RAGPipeline | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)
    configure_tracing(cfg)

    rag_pipeline = pipeline or RAGPipeline(cfg)
    limiter = SlidingWindowRateLimiter(
        max_requests=cfg.rate_limit_requests,
        window_seconds=cfg.rate_limit_window_seconds,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            await rag_pipeline.initialize()
        except StorageError as exc:
            logger.error("startup_storage_unavailable", extra={"error": str(exc)})
            if not cfg.graceful_degradation:
                raise
        yield
        await rag_pipeline.close()

    app = FastAPI(
        title="Production RAG Pipeline",
        version="0.1.0",
        description="Hybrid search (pgvector + tsvector RRF), reranking, grounded citations, evals, and OpenTelemetry.",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.pipeline = rag_pipeline
    app.state.limiter = limiter

    def _enforce_rate_limit(request: Request, response: Response | None = None) -> None:
        if not cfg.rate_limit_enabled:
            return
        forwarded = (
            request.headers.get("x-forwarded-for", "").split(",")[0].strip()
            if cfg.trust_proxy_headers
            else ""
        )
        client_key = forwarded or (request.client.host if request.client else "anonymous")
        decision = limiter.check(client_key)
        if not decision.allowed:
            RAG_RATE_LIMITED_TOTAL.inc()
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Retry later.",
                headers={
                    "Retry-After": str(decision.retry_after_seconds),
                    "X-RateLimit-Limit": str(decision.limit),
                    "X-RateLimit-Remaining": "0",
                },
            )
        if response is not None:
            response.headers["X-RateLimit-Limit"] = str(decision.limit)
            response.headers["X-RateLimit-Remaining"] = str(decision.remaining)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            return HTMLResponse("<h1>RAG Pipeline API</h1><p>Visit /docs</p>")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/health", response_model=HealthResponse)
    async def health() -> JSONResponse:
        report = await rag_pipeline.health()
        code = (
            status.HTTP_200_OK
            if report.status == "healthy"
            else status.HTTP_503_SERVICE_UNAVAILABLE
        )
        return JSONResponse(status_code=code, content=report.model_dump(mode="json"))

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> PlainTextResponse:
        return PlainTextResponse(
            content=render_prometheus_metrics().decode("utf-8"),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/documents", response_model=list[DocumentSummary])
    async def list_documents() -> list[DocumentSummary]:
        try:
            return await rag_pipeline.store.list_documents()
        except StorageError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Vector store unavailable: {exc}",
            ) from exc

    @app.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
    async def delete_document(doc_id: str) -> Response:
        try:
            await rag_pipeline.store.delete_document(doc_id)
            return Response(status_code=status.HTTP_204_NO_CONTENT)
        except StorageError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Vector store unavailable: {exc}",
            ) from exc

    @app.post("/ingest", response_model=IngestResponse)
    async def ingest_file(
        request: Request,
        response: Response,
        file: UploadFile = File(...),
    ) -> IngestResponse:
        _enforce_rate_limit(request, response)
        raw = await file.read(cfg.max_upload_bytes + 1)
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(raw) > cfg.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds MAX_UPLOAD_BYTES ({cfg.max_upload_bytes} bytes).",
            )
        filename = file.filename or "uploaded.txt"
        try:
            return await rag_pipeline.ingest_bytes(raw, source=filename)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Vector store unavailable during ingestion: {exc}",
            ) from exc

    @app.post("/ingest/text", response_model=IngestResponse)
    async def ingest_text(
        payload: IngestTextRequest,
        request: Request,
        response: Response,
    ) -> IngestResponse:
        _enforce_rate_limit(request, response)
        if len(payload.content.encode("utf-8")) > cfg.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Content exceeds MAX_UPLOAD_BYTES ({cfg.max_upload_bytes} bytes).",
            )
        try:
            return await rag_pipeline.ingest_bytes(
                payload.content,
                source=payload.source,
                doc_type=payload.doc_type,
                title=payload.title,
                metadata=payload.metadata,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Vector store unavailable during ingestion: {exc}",
            ) from exc

    @app.post("/query", response_model=QueryResponse)
    async def query_endpoint(
        payload: QueryRequest,
        request: Request,
        response: Response,
    ):
        _enforce_rate_limit(request, response)
        if payload.stream:
            return await query_stream_endpoint(payload, request)
        try:
            return await rag_pipeline.query(payload)
        except StorageError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Vector store unavailable: {exc}",
            ) from exc

    @app.post("/query/stream")
    async def query_stream_endpoint(payload: QueryRequest, request: Request) -> StreamingResponse:
        _enforce_rate_limit(request)

        async def event_generator():
            try:
                async for event_name, data in rag_pipeline.query_stream(payload):
                    yield _format_sse(event_name, data)
            except StorageError as exc:
                yield _format_sse("error", {"error": f"Vector store unavailable: {exc}"})

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


app = create_app()
