# Mind

A local-first Retrieval-Augmented Generation (RAG) pipeline and server with hybrid dense/sparse search, optional cross-encoder reranking, a built-in 3-pane Web UI, and OpenAI-compatible Open WebUI support.

**Stack:** Docling · BGE-M3 + BM25 · Qdrant Hybrid RRF · Cross-Encoder Reranker · FastAPI · OpenRouter · Open WebUI

---

## Architecture

```text
  Browser (Mind UI :8000) ──┐
                            ├──▶  FastAPI RAG Server (:8000)
  Open WebUI (:3000 / /v1) ─┘         │
                                      ├──▶ BGE-M3 + BM25 + Cross-Encoder Reranker
                                      ├──▶ Qdrant Hybrid RRF (local disk or server)
                                      ├──▶ OpenRouter LLM (rewrite + streaming)
                                      └──▶ Audit Log (./data/audit_log.jsonl)
```

Frontends **never** talk directly to Qdrant or OpenRouter. All credentials, multi-turn query rewriting, retrieval, reranking, citation formatting, and JSONL audit logging live strictly inside FastAPI, backed by a single warm `MindPipeline` instance.

---

## Quickstart

Requires Python `3.11–3.13` and [`uv`](https://docs.astral.sh/uv/).

### 1. Install

```bash
uv sync --extra dev
```

### 2. Configure

```bash
cp .env.example .env
```

Open `.env` and set `OPENROUTER_API_KEY` (plus `OPENROUTER_MODEL` or `HF_TOKEN` if desired).

> **Zero-Docker default:** Qdrant runs locally on disk at `./data/qdrant`. To use a Qdrant container instead, run `docker compose up -d qdrant` and set `QDRANT_URL=http://localhost:6333` in `.env`.

### 3. Ingest & Launch

```bash
# Ingest a file or directory (PDF, DOCX, PPTX, MD, HTML, etc.)
uv run mind ingest ./path/to/document.pdf

# Start the FastAPI server and built-in Web UI
uv run mind serve
```

Open **[http://localhost:8000](http://localhost:8000)**.

---

## Web Interfaces

### 1. Built-in 3-Pane Mind UI (`http://localhost:8000`)

Served directly by `uv run mind serve` with no extra setup:

- **Left Pane — Files Tree:** Lists indexed documents and files in `./Data/` with chunk/page counts and expandable top-level sections. Search **All Documents** or click a single file to scope retrieval.
- **Center Pane — Streaming Chat:** Dual-bubble conversation (blue user / purple assistant) with live SSE streaming, `Hybrid` / `Dense` / `Sparse` mode switching, a `Rerank` toggle, rewritten-query indicators, expandable source citations, and per-message token/latency footers.
- **Right Pane — Stats & Eval Dashboard:** Live token and latency telemetry, collection totals, retrieval evaluation gauges (`Hit@K`, `MRR@K`, `Keyword Recall`, `Avg Latency`) with one-click **Run Eval**, and a recent audit feed.

### 2. Open WebUI

Use Open WebUI as an alternative frontend while keeping all RAG logic and audit logging in FastAPI.

**Option A — Docker Compose stack (`http://localhost:3000`):**

```bash
docker compose up -d
```

Starts Qdrant (`:6333`), Mind FastAPI (`:8000`), and Open WebUI (`:3000`, pre-wired to `http://mind-api:8000/v1`).

**Option B — Existing Open WebUI instance:**

1. Run `uv run mind serve --host 0.0.0.0 --port 8000`.
2. In Open WebUI, go to **Admin Panel → Settings → Connections → OpenAI API** and add:
   - **URL:** `http://localhost:8000/v1` (`http://host.docker.internal:8000/v1` if Open WebUI runs in Docker on macOS/Windows)
   - **API Key:** `mind-local` *(placeholder; OpenRouter auth stays on the Mind server)*
3. Pick one of the exposed Mind models:

| Model ID | Retrieval Mode |
| --- | --- |
| `mind-rag` | Hybrid RRF (BGE-M3 dense + BM25 sparse) |
| `mind-rag-rerank` | Hybrid RRF + `BAAI/bge-reranker-v2-m3` cross-encoder |
| `mind-rag-sparse` | Native BM25 sparse keyword search |

---

## CLI Cheat Sheet

| Command | Example | What it does |
| --- | --- | --- |
| `ingest` | `uv run mind ingest ./Data/doc.pdf --pages 1-100 --no-ocr` | Parse with Docling, chunk (500 tok / 15% overlap), embed, and upsert to Qdrant (`--force` to re-index) |
| `serve` | `uv run mind serve --port 8000 --reload` | Start FastAPI server, Mind Web UI, and `/v1` OpenAI endpoints |
| `query` | `uv run mind query "Key findings?" --mode hybrid --rerank` | Retrieve context and synthesize an answer via OpenRouter with citations |
| `search` | `uv run mind search "Table 1.1" --mode sparse -k 5` | Search Qdrant chunks directly without calling an LLM |
| `chunk` | `uv run mind chunk 0 --vectors` | Inspect stored chunk text, metadata payload, and vector summary |
| `eval` | `uv run mind eval evals/nutrition_eval.json --compare` | Benchmark `sparse`, `dense`, `hybrid`, and `hybrid+rerank` (`Hit@K`, `MRR@K`, recall, latency) |
| `stats` | `uv run mind stats` | Show collection counts, token usage, average latencies, and active settings |
| `reset` | `uv run mind reset --yes` | Wipe and recreate the Qdrant collection |

---

## API & Audit Logging

| Endpoint | Description |
| --- | --- |
| `GET /` | Serves the 3-pane Mind Web UI (static assets under `/static`) |
| `GET /api/health` | Health status, Qdrant collection name, and indexed point count |
| `GET /api/files` | Indexed documents merged with `./Data/` files (chunks, tokens, pages, sections) |
| `GET /api/stats` | Pipeline stats, cumulative LLM usage, cached eval metrics, and recent audit entries |
| `POST /api/eval` | Runs retrieval evaluation and caches results to `./data/last_eval.json` |
| `POST /api/chat/stream` | SSE RAG chat stream (`meta`, `token`, `done`, `error` events) |
| `GET /v1/models` | OpenAI-compatible model list (`mind-rag`, `mind-rag-rerank`, `mind-rag-sparse`) |
| `POST /v1/chat/completions` | OpenAI-compatible chat completions (streaming & non-streaming) with source citations |

**Audit log:** Every chat completion on `/api/chat/stream` and `/v1/chat/completions` atomically appends a structured JSON record (timestamp, user, original & rewritten query, retrieval mode, cited files, model, token usage, retrieval/generation latency) to `./data/audit_log.jsonl` (`AUDIT_LOG_PATH`).

---

## Key Configuration

Set in `.env` (see [`.env.example`](.env.example) for all options):

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | *(required)* | OpenRouter API key for LLM synthesis and query rewriting |
| `OPENROUTER_MODEL` | `openai/gpt-4o-mini` | Default OpenRouter model ID |
| `QDRANT_URL` | *(empty)* | Remote Qdrant URL; leave empty for local disk at `QDRANT_PATH` (`./data/qdrant`) |
| `QDRANT_COLLECTION` | `mind_documents` | Qdrant collection name |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | Dense embedding model (`1024`-dim; set `HF_TOKEN` for faster Hub downloads) |
| `SEARCH_MODE` | `hybrid` | Default retrieval strategy (`hybrid`, `dense`, or `sparse`) |
| `TOP_K` | `5` | Number of context chunks retrieved per query |
| `ENABLE_RERANKER` | `false` | Enable `BAAI/bge-reranker-v2-m3` cross-encoder reranking by default |
| `ENABLE_QUERY_REWRITE` | `true` | Rewrite multi-turn follow-up questions into standalone retrieval queries |
| `API_PORT` | `8000` | FastAPI server port (`API_HOST` defaults to `127.0.0.1`; `CORS_ORIGINS` restricts allowed browser origins to local `:8000`/`:3000`) |
| `AUDIT_LOG_PATH` | `./data/audit_log.jsonl` | Destination for JSONL chat audit logs |

---

## Project Layout & Tests

```text
mind/
├── Dockerfile & docker-compose.yml   # Full Qdrant + Mind API + Open WebUI stack
├── pyproject.toml & .env.example     # Dependencies, CLI script, and env template
├── evals/nutrition_eval.json         # Golden retrieval evaluation dataset
├── src/mind/
│   ├── api/                          # FastAPI server (app.py) & Pydantic schemas
│   ├── web/                          # 3-pane Mind Web UI (index.html, styles.css, app.js)
│   ├── ingestion/                    # Docling parser & RecursiveTokenChunker
│   ├── embeddings/                   # BGE-M3 dense & BM25 sparse embedders
│   ├── retrieval/                    # Cross-encoder reranker
│   ├── vectorstore/                  # Qdrant hybrid RRF store
│   ├── llm/                          # OpenRouter streaming & query rewriting client
│   ├── eval/                         # Retrieval evaluation runner
│   ├── pipeline.py                   # End-to-end MindPipeline orchestrator
│   ├── cli.py                        # Typer + Rich CLI (`mind`)
│   ├── audit.py                      # Atomic JSONL audit logger
│   ├── config.py & models.py         # Pydantic settings & data models
└── tests/                            # Pytest suite (API, parser, chunker, store, eval, pipeline)
```

Run tests and lint checks:

```bash
uv run pytest
uv run ruff check src tests
```
