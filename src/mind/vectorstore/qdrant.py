"""Qdrant vector database wrapper supporting native hybrid (dense + BM25 sparse + RRF) search."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    Fusion,
    FusionQuery,
    HasIdCondition,
    MatchAny,
    MatchValue,
    Modifier,
    PointStruct,
    Prefetch,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from mind.embeddings.bm25 import SparseEmbedding
from mind.models import DocumentChunk, SearchMode, SearchResult

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"


def _build_filter(filters: dict[str, Any] | None) -> Filter | None:
    """Convert a simple key/value metadata dict into a Qdrant Filter."""
    if not filters:
        return None
    conditions: list[FieldCondition] = []
    for key, value in filters.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple, set)):
            conditions.append(FieldCondition(key=key, match=MatchAny(any=list(value))))
        else:
            conditions.append(FieldCondition(key=key, match=MatchValue(value=value)))
    return Filter(must=conditions) if conditions else None


def _to_qdrant_sparse(sparse: SparseEmbedding) -> SparseVector:
    return SparseVector(indices=sparse.indices, values=sparse.values)


class QdrantVectorStore:
    """Qdrant vector store supporting local disk, in-memory, and remote server modes.

    Collections are created with both a named dense vector (`dense`, cosine) and a named
    sparse vector (`bm25`, `Modifier.IDF`) for native hybrid search with Reciprocal Rank Fusion.
    """

    def __init__(
        self,
        collection_name: str = "mind_documents",
        vector_size: int = 1024,
        url: str = "",
        api_key: str = "",
        path: str | Path | None = Path("./data/qdrant"),
        in_memory: bool = False,
        client: QdrantClient | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.in_memory = in_memory

        if client is not None:
            self.client = client
        elif in_memory:
            self.client = QdrantClient(":memory:")
        elif url:
            self.client = QdrantClient(url=url, api_key=api_key or None)
        else:
            storage_path = Path(path or "./data/qdrant")
            storage_path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(storage_path))

        self.ensure_collection()

    def ensure_collection(self) -> None:
        """Create the Qdrant collection with named dense + BM25 sparse vectors if missing."""
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    DENSE_VECTOR_NAME: VectorParams(
                        size=self.vector_size,
                        distance=Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: SparseVectorParams(modifier=Modifier.IDF)
                },
            )

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
        sparse_embeddings: list[SparseEmbedding] | None = None,
        batch_size: int = 100,
    ) -> int:
        """Upsert chunks with dense embeddings and optional BM25 sparse vectors into Qdrant."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        if sparse_embeddings is not None and len(chunks) != len(sparse_embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match sparse embedding count "
                f"({len(sparse_embeddings)})."
            )
        if not chunks:
            return 0

        points: list[PointStruct] = []
        for idx, (chunk, dense_vec) in enumerate(zip(chunks, embeddings, strict=True)):
            vector_dict: dict[str, Any] = {DENSE_VECTOR_NAME: dense_vec}
            if sparse_embeddings is not None:
                vector_dict[SPARSE_VECTOR_NAME] = _to_qdrant_sparse(sparse_embeddings[idx])
            points.append(
                PointStruct(
                    id=chunk.chunk_id,
                    vector=vector_dict,
                    payload=chunk.to_payload(),
                )
            )

        for start in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[start : start + batch_size],
            )
        return len(points)

    def _query_single(
        self,
        *,
        query: list[float] | SparseVector,
        using: str,
        top_k: int,
        score_threshold: float | None,
        query_filter: Filter | None,
    ) -> Any:
        """Execute a single-vector (dense or sparse) Qdrant query."""
        return self.client.query_points(
            collection_name=self.collection_name,
            query=query,
            using=using,
            limit=top_k,
            score_threshold=score_threshold,
            query_filter=query_filter,
            with_payload=True,
        )

    @staticmethod
    def _point_to_search_result(point: Any) -> SearchResult:
        """Convert a raw Qdrant ScoredPoint into a typed SearchResult."""
        payload = point.payload or {}
        return SearchResult(
            chunk_id=str(payload.get("chunk_id", point.id)),
            doc_id=str(payload.get("doc_id", "")),
            score=float(point.score),
            text=str(payload.get("text", "")),
            filename=str(payload.get("filename", "")),
            source=str(payload.get("source", "")),
            section_path=str(payload.get("section_path", "")),
            headings=list(payload.get("headings", [])),
            page_numbers=list(payload.get("page_numbers", [])),
            element_type=str(payload.get("element_type", "text")),
            token_count=int(payload.get("token_count", 0)),
            chunk_index=int(payload.get("chunk_index", 0)),
            extra=dict(payload.get("extra", {})),
        )

    def search(
        self,
        query_vector: list[float] | None = None,
        top_k: int = 5,
        score_threshold: float = 0.0,
        filters: dict[str, Any] | None = None,
        sparse_query: SparseEmbedding | None = None,
        search_mode: SearchMode = "hybrid",
        prefetch_limit: int = 20,
        sparse_relative_threshold: float = 0.0,
    ) -> list[SearchResult]:
        """Run hybrid (dense + BM25 RRF), dense-only, or sparse-only (BM25) search.

        `score_threshold` (absolute BM25 floor) and `sparse_relative_threshold`
        (drop hits with `score < ratio * max_score`) are applied to sparse search only.
        Dense (cosine) and hybrid (rank-based RRF) scores live on different scales, so a
        single threshold would mean something different in each mode.
        """
        query_filter = _build_filter(filters)
        sparse_threshold = score_threshold if score_threshold > 0 else None
        has_dense = query_vector is not None
        has_sparse = sparse_query is not None and not sparse_query.is_empty
        used_sparse_only = False

        if search_mode == "dense":
            if not has_dense:
                raise ValueError("query_vector is required when search_mode='dense'.")
            response = self._query_single(
                query=query_vector,  # type: ignore[arg-type]
                using=DENSE_VECTOR_NAME,
                top_k=top_k,
                score_threshold=None,
                query_filter=query_filter,
            )
        elif search_mode == "sparse":
            if not has_sparse:
                return []
            used_sparse_only = True
            response = self._query_single(
                query=_to_qdrant_sparse(sparse_query),  # type: ignore[arg-type]
                using=SPARSE_VECTOR_NAME,
                top_k=top_k,
                score_threshold=sparse_threshold,
                query_filter=query_filter,
            )
        elif search_mode == "hybrid":
            if has_dense and has_sparse:
                # Prefetch top candidates from both dense and BM25 branches, then fuse via RRF.
                candidate_limit = max(top_k * 2, prefetch_limit)
                response = self.client.query_points(
                    collection_name=self.collection_name,
                    prefetch=[
                        Prefetch(
                            query=query_vector,
                            using=DENSE_VECTOR_NAME,
                            filter=query_filter,
                            limit=candidate_limit,
                        ),
                        Prefetch(
                            query=_to_qdrant_sparse(sparse_query),  # type: ignore[arg-type]
                            using=SPARSE_VECTOR_NAME,
                            filter=query_filter,
                            limit=candidate_limit,
                        ),
                    ],
                    query=FusionQuery(fusion=Fusion.RRF),
                    limit=top_k,
                    score_threshold=None,
                    with_payload=True,
                )
            elif has_dense:
                # Graceful fallback when the query had only stopwords/punctuation.
                response = self._query_single(
                    query=query_vector,  # type: ignore[arg-type]
                    using=DENSE_VECTOR_NAME,
                    top_k=top_k,
                    score_threshold=None,
                    query_filter=query_filter,
                )
            elif has_sparse:
                used_sparse_only = True
                response = self._query_single(
                    query=_to_qdrant_sparse(sparse_query),  # type: ignore[arg-type]
                    using=SPARSE_VECTOR_NAME,
                    top_k=top_k,
                    score_threshold=sparse_threshold,
                    query_filter=query_filter,
                )
            else:
                return []
        else:
            raise ValueError(
                f"Unsupported search_mode '{search_mode}'. Use 'hybrid', 'dense', or 'sparse'."
            )

        results = [self._point_to_search_result(point) for point in response.points]

        # Relative BM25 pruning: drop tail hits scoring below ratio * max_score.
        if used_sparse_only and sparse_relative_threshold > 0 and results:
            max_score = max(r.score for r in results)
            if max_score > 0:
                cutoff = max_score * sparse_relative_threshold
                results = [r for r in results if r.score >= cutoff]

        return results

    def _delete_by_field(self, key: str, value: str) -> None:
        """Delete all points matching a single exact metadata field."""
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=FilterSelector(
                filter=Filter(must=[FieldCondition(key=key, match=MatchValue(value=value))])
            ),
        )

    def has_document(self, doc_id: str) -> bool:
        """Return True if at least one chunk for this doc_id is already stored."""
        points, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            ),
            limit=1,
            with_payload=False,
            with_vectors=False,
        )
        return len(points) > 0

    def delete_document(self, doc_id: str) -> None:
        """Delete all chunks belonging to a specific document ID."""
        self._delete_by_field("doc_id", doc_id)

    def delete_source(self, source: str) -> None:
        """Delete all chunks originating from a given source path or URL."""
        self._delete_by_field("source", source)

    def delete_stale_chunks(
        self,
        *,
        keep_ids: list[str],
        doc_id: str | None = None,
        source: str | None = None,
    ) -> None:
        """Delete chunks matching `doc_id` or `source` whose IDs are NOT in `keep_ids`.

        Called after a successful upsert so leftovers from a previous version of a
        document are removed without ever leaving the document missing from the index.
        """
        should: list[FieldCondition] = []
        if doc_id:
            should.append(FieldCondition(key="doc_id", match=MatchValue(value=doc_id)))
        if source:
            should.append(FieldCondition(key="source", match=MatchValue(value=source)))
        if not should:
            return

        must_not = [HasIdCondition(has_id=keep_ids)] if keep_ids else None
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=FilterSelector(filter=Filter(should=should, must_not=must_not)),
        )

    def get_chunks(
        self,
        chunk_index: int | None = None,
        filename: str | None = None,
        element_type: str | None = None,
        limit: int = 5,
        with_vectors: bool = False,
    ) -> list[dict[str, Any]]:
        """Inspect stored chunks and their payloads (and optionally vector summaries) from Qdrant."""
        filters: dict[str, Any] = {}
        if chunk_index is not None:
            filters["chunk_index"] = chunk_index
        if filename:
            filters["filename"] = filename
        if element_type:
            filters["element_type"] = element_type

        query_filter = _build_filter(filters or None)
        collected: list[dict[str, Any]] = []
        offset: Any = None
        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=query_filter,
                limit=250,
                offset=offset,
                with_payload=True,
                with_vectors=with_vectors,
            )
            for point in points:
                entry: dict[str, Any] = {"id": str(point.id), "payload": dict(point.payload or {})}
                if with_vectors and isinstance(point.vector, dict):
                    dense = point.vector.get(DENSE_VECTOR_NAME)
                    sparse = point.vector.get(SPARSE_VECTOR_NAME)
                    if isinstance(dense, list):
                        entry["dense_dim"] = len(dense)
                        entry["dense_preview"] = [round(float(x), 4) for x in dense[:5]]
                    if sparse is not None and hasattr(sparse, "indices"):
                        entry["bm25_terms"] = len(sparse.indices)
                collected.append(entry)
            if next_offset is None:
                break
            offset = next_offset

        collected.sort(
            key=lambda item: (
                str(item["payload"].get("filename", "")),
                int(item["payload"].get("chunk_index", 0)),
            )
        )
        return collected[:limit]

    def _count_indexed_tokens(self) -> int:
        """Sum token_count across all stored chunks in the collection."""
        total = 0
        offset: Any = None
        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=500,
                offset=offset,
                with_payload=["token_count"],
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                total += int(payload.get("token_count", 0) or 0)
            if next_offset is None:
                break
            offset = next_offset
        return total

    def stats(self) -> dict[str, Any]:
        """Return collection statistics."""
        info = self.client.get_collection(self.collection_name)
        return {
            "collection": self.collection_name,
            "points_count": info.points_count or 0,
            "indexed_tokens": self._count_indexed_tokens(),
            "vector_size": self.vector_size,
            "distance": "COSINE",
            "sparse_vector": f"{SPARSE_VECTOR_NAME} (IDF)",
            "status": str(info.status),
        }

    def reset(self) -> None:
        """Drop and recreate the collection."""
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)
        self.ensure_collection()
