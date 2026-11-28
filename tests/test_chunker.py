"""Tests for RecursiveTokenChunker (500 tokens, 15% overlap = 75 tokens, tiktoken)."""

from mind.config import Settings
from mind.ingestion.chunker import RecursiveTokenChunker
from mind.models import DocumentElement, DocumentMetadata, ParsedDocument


def test_default_settings_chunk_overlap_is_15_percent() -> None:
    settings = Settings(_env_file=None)
    assert settings.chunk_size_tokens == 500
    assert settings.chunk_overlap_ratio == 0.15
    assert settings.chunk_overlap_tokens == 75
    assert settings.min_chunk_tokens == 50
    assert settings.embedding_dim == 1024
    assert settings.search_mode == "hybrid"
    assert settings.sparse_score_threshold == 0.0
    assert settings.sparse_relative_threshold == 0.4
    # BM25 thresholds above 1.0 are valid, and the legacy SCORE_THRESHOLD name still works.
    assert Settings(_env_file=None, score_threshold=12.5).sparse_score_threshold == 12.5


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


def test_chunker_attaches_table_captions_and_merges_tiny_fragments() -> None:
    body_para = " ".join(
        f"Nutrients support energy metabolism, tissue repair, and homeostasis ({i})."
        for i in range(10)
    )
    table_md = "| Nutrient | Function |\n|---|---|\n| Protein | Tissue structure |"

    parsed = ParsedDocument(
        metadata=DocumentMetadata(
            doc_id="doc-frag",
            source="/docs/nutrition.pdf",
            filename="nutrition.pdf",
            file_type="pdf",
            title="Nutrition",
            page_count=3,
            table_count=1,
            heading_count=2,
        ),
        elements=[
            # Tiny 6-token prose stub under its own heading -> should merge forward
            DocumentElement(
                content="Intro",
                element_type="heading",
                headings=["Nutrition", "Intro"],
                page_numbers=[1],
            ),
            DocumentElement(
                content="Key chapter overview note.",
                element_type="text",
                headings=["Nutrition", "Intro"],
                page_numbers=[1],
            ),
            # Full prose section
            DocumentElement(
                content="Overview",
                element_type="heading",
                headings=["Nutrition", "Overview"],
                page_numbers=[2],
            ),
            DocumentElement(
                content=body_para,
                element_type="text",
                headings=["Nutrition", "Overview"],
                page_numbers=[2],
            ),
            # Table caption right before table (even labeled as plain text) -> attaches to table
            DocumentElement(
                content="Table 1.3 Functions of Nutrients",
                element_type="text",
                headings=["Nutrition", "Overview"],
                page_numbers=[3],
            ),
            DocumentElement(
                content=table_md,
                element_type="table",
                headings=["Nutrition", "Overview"],
                page_numbers=[3],
            ),
        ],
    )

    chunker = RecursiveTokenChunker(chunk_size=500, chunk_overlap=75, min_chunk_tokens=50)
    chunks = chunker.chunk_document(parsed)

    # Should produce exactly 2 chunks: merged prose chunk + table chunk with caption attached
    assert len(chunks) == 2
    assert chunks[0].element_type == "text"
    assert "Key chapter overview note." in chunks[0].text
    assert "Nutrients support energy metabolism" in chunks[0].text
    assert chunks[0].page_numbers == [1, 2]

    assert chunks[1].element_type == "table"
    assert "Table 1.3 Functions of Nutrients" in chunks[1].text
    assert "| Protein | Tissue structure |" in chunks[1].text
    assert chunks[1].page_numbers == [3]

    # Sequential indices and totals
    assert [c.chunk_index for c in chunks] == [0, 1]
    assert all(c.total_chunks == 2 for c in chunks)
