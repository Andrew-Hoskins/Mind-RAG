"""End-to-end Mind RAG Pipeline orchestrator."""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from mind.config import Settings, get_settings
from mind.embeddings.bge import BGEEmbedder, Embedder
from mind.embeddings.bm25 import BM25SparseEmbedder, SparseEmbedder
from mind.ingestion.chunker import RecursiveTokenChunker
from mind.ingestion.parser import SUPPORTED_EXTENSIONS, DoclingParser, compute_doc_id
from mind.llm.openrouter import LLMClient, OpenRouterClient
from mind.models import RAGResponse, SearchMode, SearchResult
from mind.retrieval.reranker import CrossEncoderReranker, Reranker
from mind.vectorstore.qdrant import QdrantVectorStore

logger = logging.getLogger(__name__)


class _UsageTracker:
    """Persist cumulative LLM token counts and retrieval/generation latency atomically."""

    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._totals = self.load()

    @staticmethod
    def _empty() -> dict[str, float]:
        return {
            "queries_run": 0,
            "llm_prompt_tokens": 0,
            "llm_completion_tokens": 0,
            "llm_total_tokens": 0,
            "total_retrieval_ms": 0.0,
            "total_generation_ms": 0.0,
        }

    def load(self) -> dict[str, float]:
        """Load persisted totals from disk, or return zeroed defaults if missing/corrupt."""
        if self._path is None or not self._path.exists():
            return self._empty()
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            return {
                "queries_run": int(data.get("queries_run", 0)),
                "llm_prompt_tokens": int(data.get("llm_prompt_tokens", 0)),
                "llm_completion_tokens": int(data.get("llm_completion_tokens", 0)),
                "llm_total_tokens": int(data.get("llm_total_tokens", 0)),
                "total_retrieval_ms": float(data.get("total_retrieval_ms", 0.0)),
                "total_generation_ms": float(data.get("total_generation_ms", 0.0)),
            }
        except (OSError, ValueError, TypeError):
            return self._empty()

    def record(
        self,
        usage: dict[str, int],
        retrieval_ms: float = 0.0,
        generation_ms: float = 0.0,
    ) -> None:
        """Accumulate a single query's tokens and timings and flush atomically to disk."""
        self._totals["queries_run"] = int(self._totals["queries_run"]) + 1
        self._totals["llm_prompt_tokens"] = int(self._totals["llm_prompt_tokens"]) + int(
            usage.get("prompt_tokens", 0)
        )
        self._totals["llm_completion_tokens"] = int(self._totals["llm_completion_tokens"]) + int(
            usage.get("completion_tokens", 0)
        )
        self._totals["llm_total_tokens"] = int(self._totals["llm_total_tokens"]) + int(
            usage.get("total_tokens", 0)
        )
        self._totals["total_retrieval_ms"] = (
            float(self._totals["total_retrieval_ms"]) + retrieval_ms
        )
        self._totals["total_generation_ms"] = (
            float(self._totals["total_generation_ms"]) + generation_ms
        )
        if self._path is None:
            return
        try:
            # Atomic write via sibling temp file prevents partial JSON on crash/interrupt.
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self._path.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(self._totals, indent=2), encoding="utf-8")
            os.replace(tmp_path, self._path)
        except OSError:
            logger.debug("Could not persist usage stats to %s", self._path, exc_info=True)

    def summary(self) -> dict[str, Any]:
        """Return display-ready token totals and average retrieval/generation latencies."""
        raw = self.load() if self._path is not None else self._totals
        queries_run = int(raw["queries_run"])
        avg_ret = (raw["total_retrieval_ms"] / queries_run) if queries_run else 0.0
        avg_gen = (raw["total_generation_ms"] / queries_run) if queries_run else 0.0
        return {
            "queries_run": queries_run,
            "llm_prompt_tokens": int(raw["llm_prompt_tokens"]),
            "llm_completion_tokens": int(raw["llm_completion_tokens"]),
            "llm_total_tokens": int(raw["llm_total_tokens"]),
            "avg_retrieval_ms": round(avg_ret, 1),
            "avg_generation_ms": round(avg_gen, 1),
        }


def _ingest_summary(
    *,
    doc_id: str,
    filename: str,
    title: str,
    status: str,
    skipped: bool = False,
    pages: int = 0,
    headings: int = 0,
    tables: int = 0,
    chunks: int = 0,
    error: str | None = None,
) -> dict[str, Any]:
    """Build a uniform ingestion summary dict for indexed, skipped, or errored documents."""
    result: dict[str, Any] = {
        "doc_id": doc_id,
        "filename": filename,
        "title": title,
        "pages": pages,
        "headings": headings,
        "tables": tables,
        "chunks": chunks,
        "status": status,
        "skipped": skipped,
    }
    if error is not None:
        result["error"] = error
    return result


class MindPipeline:
    """High-level RAG pipeline combining Docling, BGE-M3 + BM25, Qdrant Hybrid RRF, and OpenRouter."""

    def __init__(
        self,
        settings: Settings | None = None,
        parser: DoclingParser | None = None,
        chunker: RecursiveTokenChunker | None = None,
        embedder: Embedder | None = None,
        sparse_embedder: SparseEmbedder | None = None,
        reranker: Reranker | None = None,
        vectorstore: QdrantVectorStore | None = None,
        llm: LLMClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.parser = parser or DoclingParser()
        self.chunker = chunker or RecursiveTokenChunker(
            chunk_size=self.settings.chunk_size_tokens,
            chunk_overlap=self.settings.chunk_overlap_tokens,
            min_chunk_tokens=self.settings.min_chunk_tokens,
            encoding_name=self.settings.tiktoken_encoding,
        )
        self.embedder: Embedder = embedder or BGEEmbedder(
            model_name=self.settings.embedding_model,
            dimension=self.settings.embedding_dim,
            device=self.settings.embedding_device,
            batch_size=self.settings.embedding_batch_size,
            query_instruction=self.settings.bge_query_instruction,
        )
        self.sparse_embedder: SparseEmbedder = sparse_embedder or BM25SparseEmbedder()
        self.reranker: Reranker = reranker or CrossEncoderReranker(
            model_name=self.settings.reranker_model,
            device=self.settings.embedding_device,
            max_length=self.settings.reranker_max_length,
        )
        self.vectorstore = vectorstore or QdrantVectorStore(
            collection_name=self.settings.qdrant_collection,
            vector_size=self.settings.embedding_dim,
            url=self.settings.qdrant_url,
            api_key=self.settings.qdrant_api_key,
            path=self.settings.qdrant_path,
        )
        self.llm: LLMClient = llm or OpenRouterClient(
            api_key=self.settings.openrouter_api_key,
            model=self.settings.openrouter_model,
            base_url=self.settings.openrouter_base_url,
            site_url=self.settings.openrouter_site_url,
            app_name=self.settings.openrouter_app_name,
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
            timeout=self.settings.llm_timeout_seconds,
            max_retries=self.settings.llm_max_retries,
        )
        usage_path = (
            None
            if getattr(self.vectorstore, "in_memory", False)
            else self.settings.qdrant_path / "usage_stats.json"
        )
        self._usage = _UsageTracker(usage_path)

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest_file(
        self,
        source: str | Path,
        page_range: tuple[int, int] | None = None,
        skip_existing: bool = True,
    ) -> dict[str, Any]:
        """Parse with Docling, chunk, embed (dense + BM25 sparse), and upsert to Qdrant.

        Idempotent by default:
        - When `skip_existing=True`, skips unchanged files/slices already present in Qdrant.
        - Crash-safe updates: new chunks are embedded and upserted *first*; only afterwards are
          stale chunks for the same `doc_id` (and same `source` for full-document ingests)
          removed, so an interrupted re-ingest never leaves the document missing.
        """
        source_str = str(source)
        source_path = (
            Path(source) if not source_str.startswith(("http://", "https://")) else None
        )

        # Fast-path idempotency check before invoking Docling (avoids expensive re-parsing).
        if skip_existing and (source_path is None or source_path.is_file()):
            resolved = str(source_path.resolve()) if source_path is not None else source_str
            expected_doc_id = compute_doc_id(resolved, path=source_path, page_range=page_range)
            if self.vectorstore.has_document(expected_doc_id):
                filename = (
                    source_path.name
                    if source_path is not None
                    else (resolved.rstrip("/").split("/")[-1] or "remote_document")
                )
                return _ingest_summary(
                    doc_id=expected_doc_id,
                    filename=filename,
                    title=Path(filename).stem,
                    status="skipped",
                    skipped=True,
                )

        parsed = (
            self.parser.parse(source, page_range=page_range)
            if page_range is not None
            else self.parser.parse(source)
        )

        # Secondary check for custom/mock parsers that supply their own doc_id.
        if skip_existing and self.vectorstore.has_document(parsed.metadata.doc_id):
            return _ingest_summary(
                doc_id=parsed.metadata.doc_id,
                filename=parsed.metadata.filename,
                title=parsed.metadata.title,
                pages=parsed.metadata.page_count,
                headings=parsed.metadata.heading_count,
                tables=parsed.metadata.table_count,
                status="skipped",
                skipped=True,
            )

        chunks = self.chunker.chunk_document(parsed)

        # 1) Embed and upsert the new version first. If anything fails or is interrupted
        #    here, the previously indexed version is still fully intact in Qdrant.
        if chunks:
            texts_for_index = [c.contextual_text for c in chunks]
            embeddings = self.embedder.embed_documents(texts_for_index)
            sparse_embeddings = self.sparse_embedder.embed_documents(texts_for_index)
            self.vectorstore.upsert_chunks(
                chunks,
                embeddings,
                sparse_embeddings=sparse_embeddings,
            )

        # 2) Only then remove stale chunks from earlier versions (e.g. an edited file that
        #    now has fewer chunks, or a changed file whose content hash/doc_id changed).
        #    Page-slice ingests only clean up their own slice, never the whole source.
        self.vectorstore.delete_stale_chunks(
            keep_ids=[c.chunk_id for c in chunks],
            doc_id=parsed.metadata.doc_id,
            source=parsed.metadata.source if page_range is None else None,
        )

        return _ingest_summary(
            doc_id=parsed.metadata.doc_id,
            filename=parsed.metadata.filename,
            title=parsed.metadata.title,
            pages=parsed.metadata.page_count,
            headings=parsed.metadata.heading_count,
            tables=parsed.metadata.table_count,
            chunks=len(chunks),
            status="indexed",
        )

    def ingest_directory(
        self,
        directory: str | Path,
        recursive: bool = True,
        skip_existing: bool = True,
        continue_on_error: bool = True,
    ) -> list[dict[str, Any]]:
        """Ingest all Docling-supported files in a directory with per-file error isolation."""
        root = Path(directory)
        if not root.is_dir():
            raise NotADirectoryError(f"Directory not found: {root}")

        pattern = "**/*" if recursive else "*"
        files = sorted(
            p
            for p in root.glob(pattern)
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        summaries: list[dict[str, Any]] = []
        for file_path in files:
            try:
                summaries.append(self.ingest_file(file_path, skip_existing=skip_existing))
            except Exception as exc:
                if not continue_on_error:
                    raise
                logger.warning("Failed to ingest %s: %s", file_path, exc)
                summaries.append(
                    _ingest_summary(
                        doc_id="",
                        filename=file_path.name,
                        title=file_path.stem,
                        status=f"error: {exc}",
                        error=str(exc),
                    )
                )
        return summaries

    # ------------------------------------------------------------------
    # Retrieval & RAG Generation
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        filters: dict[str, Any] | None = None,
        search_mode: SearchMode | None = None,
        rerank: bool | None = None,
    ) -> list[SearchResult]:
        """Retrieve relevant chunks from Qdrant (hybrid/dense/sparse) with optional reranking."""
        mode: SearchMode = search_mode or self.settings.search_mode
        final_top_k = top_k or self.settings.top_k
        use_rerank = self.settings.enable_reranker if rerank is None else rerank
        fetch_k = (
            max(final_top_k * 3, self.settings.reranker_candidates)
            if use_rerank
            else final_top_k
        )

        # Only invoke the dense or sparse encoder required by the active search mode.
        query_vector = self.embedder.embed_query(query) if mode in ("hybrid", "dense") else None
        sparse_query = (
            self.sparse_embedder.embed_query(query) if mode in ("hybrid", "sparse") else None
        )
        candidates = self.vectorstore.search(
            query_vector=query_vector,
            sparse_query=sparse_query,
            top_k=fetch_k,
            # Minimum BM25 score and relative cutoff; only applied in sparse mode.
            score_threshold=(
                self.settings.sparse_score_threshold
                if score_threshold is None
                else score_threshold
            ),
            sparse_relative_threshold=self.settings.sparse_relative_threshold,
            filters=filters,
            search_mode=mode,
            prefetch_limit=max(self.settings.hybrid_prefetch_limit, fetch_k),
        )
        if use_rerank and candidates:
            return self.reranker.rerank(query=query, results=candidates, top_k=final_top_k)
        return candidates

    def query(
        self,
        question: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        filters: dict[str, Any] | None = None,
        model: str | None = None,
        search_mode: SearchMode | None = None,
        max_tokens: int | None = None,
        rerank: bool | None = None,
    ) -> RAGResponse:
        """Run full RAG: retrieve relevant chunks from Qdrant and synthesize an answer via OpenRouter."""
        t_ret = time.perf_counter()
        sources = self.retrieve(
            query=question,
            top_k=top_k,
            score_threshold=score_threshold,
            filters=filters,
            search_mode=search_mode,
            rerank=rerank,
        )
        retrieval_ms = (time.perf_counter() - t_ret) * 1000.0

        gen_kwargs: dict[str, Any] = {
            "question": question,
            "contexts": sources,
            "model": model,
        }
        if max_tokens is not None:
            gen_kwargs["max_tokens"] = max_tokens

        t_gen = time.perf_counter()
        answer, model_used, usage = self.llm.generate(**gen_kwargs)
        generation_ms = (time.perf_counter() - t_gen) * 1000.0

        self._usage.record(usage, retrieval_ms=retrieval_ms, generation_ms=generation_ms)
        return RAGResponse(
            question=question,
            answer=answer,
            model=model_used,
            sources=sources,
            usage=usage,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
        )

    # ------------------------------------------------------------------
    # Observability & Maintenance
    # ------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        """Return Qdrant collection, token usage, timing, and pipeline configuration stats."""
        return {
            **self.vectorstore.stats(),
            **self._usage.summary(),
            "embedding_model": self.settings.embedding_model,
            "search_mode": self.settings.search_mode,
            "reranker_enabled": self.settings.enable_reranker,
            "reranker_model": self.settings.reranker_model,
            "chunk_size_tokens": self.settings.chunk_size_tokens,
            "chunk_overlap_tokens": self.settings.chunk_overlap_tokens,
            "openrouter_model": self.settings.openrouter_model,
        }

    def reset(self) -> None:
        """Clear and recreate the Qdrant collection."""
        self.vectorstore.reset()
