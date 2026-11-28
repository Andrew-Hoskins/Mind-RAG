"""Tests for RecursiveTokenChunker (500 tokens, 15% overlap = 75 tokens, tiktoken)."""

from mind.config import Settings
from mind.ingestion.chunker import RecursiveTokenChunker
from mind.models import DocumentElement, DocumentMetadata, ParsedDocument


def test_default_settings_chunk_overlap_is_15_percent() -> None:
    settings = Settings(_env_file=None)
    assert settings.chunk_size_tokens == 500
    assert settings.chunk_overlap_ratio == 0.15
    assert settings.chunk_overlap_tokens == 75
    assert settings.embedding_dim == 1024
    assert settings.search_mode == "hybrid"


def test_chunker_respects_500_token_limit_and_preserves_metadata() -> None:
    # Build a long section (~1100 tokens) plus a separate table element
    long_text = " ".join(
        f"Sentence number {i} discusses retrieval augmented generation pipelines and vector search."
        for i in range(120)
    )
    table_md = "| Metric | Value |\n|---|---|\n| Recall@5 | 0.94 |\n| MRR | 0.88 |"

    parsed = ParsedDocument(
        metadata=DocumentMetadata(
            doc_id="doc-123",
            source="/docs/architecture.pdf",
            filename="architecture.pdf",
            file_type="pdf",
            title="Mind Architecture",
            page_count=4,
            table_count=1,
            heading_count=2,
        ),
        elements=[
            DocumentElement(
                content="Overview",
                element_type="heading",
                headings=["Mind Architecture", "Overview"],
                page_numbers=[1],
            ),
            DocumentElement(
                content=long_text,
                element_type="text",
                headings=["Mind Architecture", "Overview"],
                page_numbers=[1, 2],
            ),
            DocumentElement(
                content=table_md,
                element_type="table",
                headings=["Mind Architecture", "Benchmarks"],
                page_numbers=[3],
                extra={"table_index": 1, "num_rows": 3, "num_cols": 2},
            ),
        ],
    )

    chunker = RecursiveTokenChunker(chunk_size=500, chunk_overlap=75, encoding_name="cl100k_base")
    chunks = chunker.chunk_document(parsed)

    assert len(chunks) >= 4  # Multiple prose chunks + 1 table chunk
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert chunk.total_chunks == len(chunks)
        assert chunk.token_count <= 500
        assert chunk.doc_id == "doc-123"
        assert chunk.filename == "architecture.pdf"

    prose_chunks = [c for c in chunks if c.element_type == "text"]
    assert len(prose_chunks) >= 3
    assert prose_chunks[0].section_path == "Mind Architecture > Overview"
    assert prose_chunks[0].page_numbers == [1, 2]

    table_chunks = [c for c in chunks if c.element_type == "table"]
    assert len(table_chunks) == 1
    assert table_chunks[0].section_path == "Mind Architecture > Benchmarks"
    assert table_chunks[0].page_numbers == [3]
    assert "| Recall@5 | 0.94 |" in table_chunks[0].text
