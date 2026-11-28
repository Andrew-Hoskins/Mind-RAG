# Mind — RAG Pipeline

A modular Retrieval-Augmented Generation (RAG) pipeline built with:

1. **Docling** — Structured document parsing extracting text, heading hierarchies, tables (as Markdown), page numbers, bounding boxes, and document metadata (with `--pages` slicing, `--no-ocr` for born-digital PDFs, idempotent skip-unchanged, and delete-before-upsert).
2. **BGE-M3 (`BAAI/bge-m3`, 1024-dim, 8,192-token context) + Native BM25 Sparse + Recursive Token Chunking** — LangChain's `RecursiveCharacterTextSplitter` with `tiktoken` (`cl100k_base`), configured for **500 tokens** with **15% overlap (75 tokens)** while preserving section & page metadata.
3. **Qdrant Hybrid Search + Two-Stage Cross-Encoder Reranker** — Stores named **1024-dim cosine dense vectors** (`dense`) and **BM25 sparse vectors** (`bm25`, `Modifier.IDF`) fused natively via **Reciprocal Rank Fusion (RRF)** (`hybrid`, `dense`, or `sparse`), with optional second-stage **Cross-Encoder reranking** (`BAAI/bge-reranker-v2-m3`).
4. **OpenRouter & Eval Harness** — Unified LLM gateway with configurable timeouts/retries, per-query & cumulative token + latency tracking, chunk inspection (`mind chunk`), and a retrieval evaluation suite (`mind eval`).

## Project Structure

```text
mind/
├── pyproject.toml
├── .env.example
├── docker-compose.yml
├── evals/
│   └── nutrition_eval.json    # Golden retrieval evaluation dataset
├── src/mind/
│   ├── config.py              # Pydantic Settings (including HF_TOKEN export)
│   ├── models.py              # ParsedDocument, DocumentChunk, SearchResult, RAGResponse
│   ├── ingestion/
│   │   ├── parser.py          # DoclingParser (headings, tables, pages, metadata)
│   │   └── chunker.py         # RecursiveTokenChunker (500 tokens, 15% overlap, tiktoken)
│   ├── embeddings/
│   │   ├── bge.py             # BGEEmbedder (BAAI/bge-m3, 1024-dim, 8192-token context)
│   │   └── bm25.py            # BM25SparseEmbedder (native BM25 TF for Qdrant Modifier.IDF)
│   ├── retrieval/
│   │   └── reranker.py        # CrossEncoderReranker (BAAI/bge-reranker-v2-m3)
│   ├── vectorstore/
│   │   └── qdrant.py          # QdrantVectorStore (dense + BM25 hybrid RRF; disk / memory / remote)
│   ├── eval/
│   │   └── runner.py          # Hit@K, MRR@K, Keyword Recall & latency evaluation runner
│   ├── llm/
│   │   └── openrouter.py      # OpenRouterClient (with timeouts & retries)
│   ├── pipeline.py            # MindPipeline orchestrator + atomic usage/timing tracker
│   └── cli.py                 # Typer + Rich CLI
└── tests/
```

## Quickstart

### 1. Install dependencies with `uv`

```bash
uv sync --extra dev
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY (and optionally OPENROUTER_MODEL, HF_TOKEN)
```

> **Qdrant storage**: By default, Mind uses local persistent Qdrant storage at `./data/qdrant` so you don't need Docker running. To use a Qdrant server instead, run `docker compose up -d` and set `QDRANT_URL=http://localhost:6333` in `.env`.

### 3. Use the CLI

```bash
# Ingest a single document (PDF, DOCX, PPTX, MD, HTML, etc.) or directory
uv run mind ingest ./path/to/document.pdf

# Ingest a page range of a large digital PDF without OCR (idempotent; pass --force to re-index)
uv run mind ingest ./Data/human-nutrition-text.pdf --pages 1-100 --no-ocr

# Search Qdrant (modes: hybrid [default], dense, sparse; optional --rerank)
uv run mind search "What are the Q3 revenue numbers?" --top-k 5 --mode hybrid
uv run mind search "Table 1.1 molybdenum" --mode sparse

# Ask a question with OpenRouter RAG synthesis (shows token usage + retrieval/generation time)
uv run mind query "Summarize the key findings in the report"

# Override search mode, reranking, max tokens, or OpenRouter model
uv run mind query "Compare the tables" --mode hybrid --rerank --model anthropic/claude-3.5-sonnet

# Inspect stored chunks, metadata, and optional vector summaries
uv run mind chunk 0 --vectors

# Measure retrieval quality (Hit@K, MRR@K, Keyword Recall, Latency)
uv run mind eval evals/nutrition_eval.json --compare --verbose

# Check collection, indexed tokens, cumulative LLM tokens, avg latency, and pipeline stats
uv run mind stats
```

### 4. Use in Python

```python
from mind import MindPipeline

pipeline = MindPipeline()
pipeline.ingest_file("report.pdf")

response = pipeline.query("What were the key metrics?")
print(response.answer)
for src in response.sources:
    print(src.filename, src.section_path, src.page_numbers, f"{src.score:.3f}")
```

## Running Tests

```bash
uv run pytest
```
