# Production RAG Pipeline

A production-oriented Retrieval-Augmented Generation (RAG) service built with **FastAPI**, **PostgreSQL (`pgvector` + `tsvector`)**, **Reciprocal Rank Fusion (RRF)**, **pluggable cross-encoder reranking**, **verified inline citations**, **automated evals in CI**, **OpenTelemetry tracing**, and **Prometheus metrics**.

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion Pipeline (/ingest)"]
        L["Loaders<br/>PDF · Markdown · HTML · TXT"] --> C["Structure-Aware Chunker<br/>Overlap + Source/Section/Page"]
        C --> E["Embeddings<br/>OpenAI · FastEmbed · Deterministic"]
        E --> DB[("PostgreSQL 16<br/>pgvector HNSW + tsvector GIN")]
    end

    subgraph Query["Query Pipeline (/query, /query/stream)"]
        U["Client / Chat UI"] --> RL["Sliding-Window<br/>Rate Limiter"]
        RL --> RW["Query Rewriter &<br/>Injection Guardrail"]
        RW --> D["Dense Search<br/>pgvector cosine"]
        RW --> S["Sparse Search<br/>tsvector OR-tsquery / BM25"]
        D --> RRF["Reciprocal Rank<br/>Fusion (k=60)"]
        S --> RRF
        RRF --> RR["Reranker<br/>bge-reranker · Cohere · Lexical"]
        RR --> TH{"Score >= Threshold?"}
        TH -- No --> REF["Structured Refusal<br/>(skip LLM call)"]
        TH -- Yes --> GEN["Grounded LLM Generation<br/>(SSE Streaming)"]
        GEN --> CV["Citation Verifier<br/>Strip invalid [n]"]
        CV --> U
    end

    subgraph Obs["Observability"]
        OTEL["OpenTelemetry Spans<br/>Jaeger (:16686)"]
        PROM["Prometheus Metrics<br/>/metrics (:9090)"]
        LOGS["Structured JSON Logs<br/>trace_id + stage latencies"]
    end

    Query -.-> OTEL
    Query -.-> PROM
    Query -.-> LOGS
```

---

## Quickstart (Docker Compose)

Run the full local stack (**PostgreSQL + pgvector**, **FastAPI RAG service + Chat UI**, **Jaeger**, and **Prometheus**):

```bash
cp .env.example .env
# Optional: set OPENAI_API_KEY and LLM_PROVIDER=openai / EMBEDDING_PROVIDER=openai in .env
docker compose up -d --build
```

Seed the sample internal engineering documentation corpus (Markdown, HTML, and multi-page PDF):

```bash
python3 scripts/seed_corpus.py http://localhost:8000
```

Open:
- **Chat UI**: http://localhost:8000/
- **API Docs (Swagger)**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health
- **Prometheus Metrics**: http://localhost:8000/metrics
- **Jaeger Trace UI**: http://localhost:16686/
- **Prometheus UI**: http://localhost:9090/

### Example API Calls

```bash
# Non-streaming grounded query
curl -s http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What HTTP status code and error code are returned when rate limits are exceeded?"}' | jq

# Streaming SSE query
curl -N http://localhost:8000/query/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the RPO and RTO targets for PostgreSQL?", "stream": true}'
```

---

## Configuration

Every pipeline parameter is driven by environment variables (see `.env.example` and `src/rag/config.py`):

| Variable | Default | Purpose |
|---|---|---|
| `STORAGE_BACKEND` | `postgres` | `postgres` (`pgvector` + `tsvector`) or `memory` (BM25 + cosine for tests/CI) |
| `DATABASE_URL` | `postgresql://rag:rag@localhost:5432/ragdb` | PostgreSQL connection string |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `700` / `120` | Structure-aware chunk sizing & overlap in characters |
| `EMBEDDING_PROVIDER` | `deterministic` | `openai`, `local` (FastEmbed ONNX), or `deterministic` |
| `EMBEDDING_MODEL` / `EMBEDDING_DIMENSIONS` | `text-embedding-3-small` / `384` | Embedding model and vector dimension |
| `DENSE_TOP_K` / `SPARSE_TOP_K` / `FUSION_TOP_K` | `15` / `15` / `12` | Candidate pool sizes per retrieval stage |
| `RRF_K` / `DENSE_WEIGHT` / `SPARSE_WEIGHT` | `60` / `1.0` / `1.0` | Reciprocal Rank Fusion smoothing and weighting |
| `RERANKER_PROVIDER` / `RERANKER_MODEL` | `lexical` / `BAAI/bge-reranker-base` | `cross_encoder`, `cohere`, or `lexical` |
| `FINAL_TOP_K` / `RERANK_SCORE_THRESHOLD` | `5` / `0.18` | Post-rerank truncation and minimum relevance score |
| `LLM_PROVIDER` / `LLM_MODEL` | `extractive` / `gpt-4o-mini` | `openai` (any OpenAI-compatible API via `OPENAI_BASE_URL`) or `extractive` |
| `MIN_CONFIDENCE_SCORE` | `0.18` | Triggers refusal guardrail below this top rerank score |
| `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW_SECONDS` | `60` / `60` | Per-client sliding-window rate limit |
| `GRACEFUL_DEGRADATION` | `true` | Fall back across dense→sparse, rerank→RRF, and LLM→extractive on outages |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | *(empty)* | OTLP HTTP trace collector (e.g., `http://jaeger:4318`) |

---

## Evaluation Results

Run locally or in CI (`.github/workflows/ci.yml`):

```bash
python evals/run_evals.py --ci --min-recall 0.85 --min-faithfulness 0.75 --min-refusal 0.90
```

Evaluated against `evals/golden_dataset.json` (16 queries: 13 answerable across Markdown, HTML, and multi-page PDF + 3 out-of-domain unanswerable queries) on live **PostgreSQL 16 (`pgvector` HNSW + `tsvector` GIN)**:

| Retrieval Strategy | Recall@3 | Recall@5 | MRR | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|
| `dense_only` | 100.00% | 100.00% | 1.000 | 2.01 | 2.42 |
| `sparse_only` | 100.00% | 100.00% | 0.962 | 1.02 | 1.74 |
| `hybrid_rrf` | 100.00% | 100.00% | 1.000 | 2.12 | 2.24 |
| `hybrid_rrf_rerank` | 100.00% | 100.00% | 1.000 | 3.29 | 3.63 |

**End-to-End Quality (Hybrid RRF + Rerank, Postgres)**:
- **Answer Faithfulness**: `94.29%`
- **Fact Coverage**: `87.18%`
- **Citation Precision**: `96.15%`
- **Refusal Accuracy (Out-of-Domain)**: `100.00%`
- **Answerable Completion Rate**: `100.00%`
- **End-to-End Latency**: `p50 3.67ms` / `p95 4.35ms`

---

## Failure Modes Found During Testing & Mitigations

1. **Cold-start chicken-and-egg with `psycopg_pool` + `pgvector`**
   - *Failure mode*: On a fresh Postgres container, `AsyncConnectionPool(..., configure=register_vector_async)` failed to open connections with `vector type not found in the database` because `register_vector_async` ran *before* `CREATE EXTENSION IF NOT EXISTS vector;` executed.
   - *Mitigation*: Added a single autocommit bootstrap connection in `PostgresVectorStore.initialize()` to install the `vector` extension before opening the connection pool.

2. **Postgres `plainto_tsquery` AND-semantics causing zero-recall on natural-language questions**
   - *Failure mode*: Passing a full user question like *"What HTTP status code and error code are returned when rate limits are exceeded?"* into `plainto_tsquery('english', ...)` requires **every** stemmed word to appear in the same chunk. A single missing synonym (e.g., `"status"` vs `"HTTP 429"`) dropped sparse recall to 0%.
   - *Mitigation*: Built `build_or_tsquery()` in `src/rag/storage/postgres.py` to strip stopwords/punctuation and construct an OR-joined `to_tsquery` ranked by `ts_rank_cd(tsv, q, 32)` with weighted `title` (A) / `section` (B) / `content` (C) vectors.

3. **Faithfulness false negatives from evaluating against truncated UI snippets**
   - *Failure mode*: On the first CI eval run, Answer Faithfulness scored **58.66%** (failing the 75% CI gate) even though answers were grounded verbatim. Inspection showed the harness compared the answer against `Citation.snippet` (truncated to 240 chars for UI cards) instead of the full 700-char retrieved chunk.
   - *Mitigation*: Added `VectorStore.get_chunks_by_ids()` and updated `evals/run_evals.py` to verify answer claims against the full text of cited chunks, raising measured faithfulness to **94.29%**.

4. **Citation dilution from fixed top-N sentence/context stuffing**
   - *Failure mode*: Always pulling 3 sentences regardless of relative relevance caused low-scoring secondary chunks from unrelated documents to be cited alongside the primary chunk, dragging Citation Precision down to **87.18%**.
   - *Mitigation*: Added a relative score cutoff (`max(0.25, top_score * 0.6)`) plus post-generation citation verification (`verify_and_extract_citations`) that strips any out-of-range `[n]` markers, raising Citation Precision to **96.15%**.

5. **Short documents silently dropped by `MIN_CHUNK_CHARS` during ingestion**
   - *Failure mode*: A 39-character test note fell below `MIN_CHUNK_CHARS=40`, resulting in `chunks_indexed=0` and unexpected `no_matching_documents` refusals during fault-injection tests.
   - *Mitigation*: Exposed `chunks_indexed` directly in `IngestResponse` and structured logs (`document_ingested`), and made `MIN_CHUNK_CHARS` env-configurable.

6. **Partial infrastructure outages (embedding API / reranker / LLM down)**
   - *Failure mode*: Without isolation, an upstream OpenAI or Cohere timeout crashes the entire `/query` request even when Postgres `tsvector` search is healthy.
   - *Mitigation*: Implemented stage-level graceful degradation (`GRACEFUL_DEGRADATION=true`): dense failure falls back to sparse-only, reranker failure falls back to RRF order, and LLM failure falls back to extractive synthesis — all flagged with `degraded: true` and `warnings` in the response and Prometheus metrics.

---

## Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

ruff check src tests evals scripts
pytest -v
python evals/run_evals.py --ci
```
