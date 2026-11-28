"""Tests for QdrantVectorStore (dense, BM25 sparse, hybrid RRF, filtering, deletion)."""

import math
import uuid

from mind.embeddings.bm25 import BM25SparseEmbedder
from mind.models import DocumentChunk
from mind.vectorstore.qdrant import QdrantVectorStore


def _unit_vector(dim: int, active_index: int) -> list[float]:
    vec = [0.0] * dim
    vec[active_index] = 1.0
    return vec


def test_qdrant_upsert_search_filter_and_delete() -> None:
    store = QdrantVectorStore(
        collection_name="test_mind",
        vector_size=1024,
        in_memory=True,
    )
    bm25 = BM25SparseEmbedder()

    chunk_a = DocumentChunk(
        chunk_id=str(uuid.uuid4()),
        doc_id="doc-a",
        text="Docling extracts tables and headings from PDF files.",
        token_count=10,
        chunk_index=0,
        total_chunks=1,
        element_type="text",
        headings=["Ingestion"],
        section_path="Ingestion",
        page_numbers=[1],
        source="/tmp/a.pdf",
        filename="a.pdf",
        file_type="pdf",
        title="Doc A",
    )
    chunk_b = DocumentChunk(
        chunk_id=str(uuid.uuid4()),
        doc_id="doc-b",
        text="| Model | Dim |\n|---|---|\n| BGE-M3 | 1024 |",
        token_count=14,
        chunk_index=0,
        total_chunks=1,
        element_type="table",
        headings=["Models"],
        section_path="Models",
        page_numbers=[2],
        source="/tmp/b.pdf",
        filename="b.pdf",
        file_type="pdf",
        title="Doc B",
    )

    sparse_vecs = bm25.embed_documents([chunk_a.text, chunk_b.text])
    count = store.upsert_chunks(
        [chunk_a, chunk_b],
        [_unit_vector(1024, 0), _unit_vector(1024, 1)],
        sparse_embeddings=sparse_vecs,
    )
    assert count == 2
    assert store.stats()["points_count"] == 2

    # Dense search
    results = store.search(_unit_vector(1024, 1), top_k=2, search_mode="dense")
    assert len(results) == 2
    assert results[0].doc_id == "doc-b"
    assert results[0].element_type == "table"
    assert results[0].section_path == "Models"
    assert results[0].page_numbers == [2]
    assert math.isclose(results[0].score, 1.0, rel_tol=1e-4)

    # Sparse BM25 search matches exact lexical term even without dense vector
    sparse_hits = store.search(
        sparse_query=bm25.embed_query("Docling PDF headings"),
        top_k=2,
        search_mode="sparse",
    )
    assert len(sparse_hits) == 1
    assert sparse_hits[0].doc_id == "doc-a"

    # Hybrid search (dense + BM25 RRF)
    hybrid_hits = store.search(
        query_vector=_unit_vector(1024, 1),
        sparse_query=bm25.embed_query("BGE-M3 1024"),
        top_k=2,
        search_mode="hybrid",
    )
    assert len(hybrid_hits) >= 1
    assert hybrid_hits[0].doc_id == "doc-b"

    # Filter by element_type
    filtered = store.search(
        _unit_vector(1024, 1),
        top_k=5,
        filters={"element_type": "text"},
        search_mode="dense",
    )
    assert len(filtered) == 1
    assert filtered[0].doc_id == "doc-a"

    # Score threshold is ignored for dense and hybrid search (different score scales)...
    assert len(store.search(_unit_vector(1024, 1), top_k=2, score_threshold=5.0, search_mode="dense")) == 2
    hybrid_strict = store.search(
        query_vector=_unit_vector(1024, 1),
        sparse_query=bm25.embed_query("BGE-M3 1024"),
        top_k=2,
        score_threshold=5.0,
        search_mode="hybrid",
    )
    assert len(hybrid_strict) >= 1

    # ...but applied to sparse BM25 search, where values above 1.0 are valid.
    sparse_q = bm25.embed_query("Docling PDF headings")
    assert store.search(sparse_query=sparse_q, top_k=2, score_threshold=1000.0, search_mode="sparse") == []
    assert len(store.search(sparse_query=sparse_q, top_k=2, score_threshold=0.01, search_mode="sparse")) == 1

    # Relative BM25 threshold drops weak partial matches while keeping strong matches
    chunk_c = DocumentChunk(
        chunk_id=str(uuid.uuid4()),
        doc_id="doc-c",
        text="A generic PDF note without the other query terms.",
        token_count=9,
        chunk_index=0,
        total_chunks=1,
        element_type="text",
        headings=["Misc"],
        section_path="Misc",
        page_numbers=[3],
        source="/tmp/c.pdf",
        filename="c.pdf",
        file_type="pdf",
        title="Doc C",
    )
    store.upsert_chunks([chunk_c], [_unit_vector(1024, 2)], sparse_embeddings=bm25.embed_documents([chunk_c.text]))
    all_sparse = store.search(sparse_query=sparse_q, top_k=5, search_mode="sparse", sparse_relative_threshold=0.0)
    pruned_sparse = store.search(sparse_query=sparse_q, top_k=5, search_mode="sparse", sparse_relative_threshold=0.4)
    assert len(all_sparse) == 2
    assert len(pruned_sparse) == 1
    assert pruned_sparse[0].doc_id == "doc-a"
    store.delete_document("doc-c")

    # Delete by doc_id
    store.delete_document("doc-b")
    assert store.stats()["points_count"] == 1
