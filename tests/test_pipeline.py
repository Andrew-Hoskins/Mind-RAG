"""End-to-end tests for MindPipeline using lightweight fake parser, embedder, and LLM."""

from pathlib import Path

from mind.config import Settings
from mind.ingestion.chunker import RecursiveTokenChunker
from mind.models import DocumentElement, DocumentMetadata, ParsedDocument, SearchResult
from mind.pipeline import MindPipeline
from mind.vectorstore.qdrant import QdrantVectorStore


class _FakeParser:
    def parse(self, source: str | Path) -> ParsedDocument:
        return ParsedDocument(
            metadata=DocumentMetadata(
                doc_id="doc-pipeline-1",
                source=str(source),
                filename="guide.md",
                file_type="md",
                title="Mind Guide",
                page_count=1,
                heading_count=1,
                table_count=0,
            ),
            elements=[
                DocumentElement(
                    content="Configuration",
                    element_type="heading",
                    headings=["Mind Guide", "Configuration"],
                    page_numbers=[1],
                ),
                DocumentElement(
                    content="Mind uses BGE-base with 768 dimensions and Qdrant for vector storage.",
                    element_type="text",
                    headings=["Mind Guide", "Configuration"],
                    page_numbers=[1],
                ),
            ],
        )


class _FakeEmbedder:
    dimension = 1024

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * 1024
        vec[0] = 1.0 if "Qdrant" in text or "vector" in text.lower() else 0.5
        vec[1] = 0.5
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


class _FakeLLM:
    def generate(
        self,
        question: str,
        contexts: list[SearchResult],
        model: str | None = None,
        system_prompt: str | None = None,
    ) -> tuple[str, str, dict[str, int]]:
        return (
            f"Based on [1], Mind uses Qdrant for vector storage ({len(contexts)} source).",
            model or "openai/gpt-4o-mini",
            {"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65},
        )


def test_end_to_end_pipeline_ingest_and_query() -> None:
    settings = Settings(_env_file=None)
    store = QdrantVectorStore(collection_name="test_e2e", vector_size=1024, in_memory=True)

    pipeline = MindPipeline(
        settings=settings,
        parser=_FakeParser(),  # type: ignore[arg-type]
        chunker=RecursiveTokenChunker(chunk_size=500, chunk_overlap=75, min_chunk_tokens=0),
        embedder=_FakeEmbedder(),
        vectorstore=store,
        llm=_FakeLLM(),
    )

    summary = pipeline.ingest_file("guide.md")
    assert summary["chunks"] == 1
    assert summary["filename"] == "guide.md"

    for mode in ("hybrid", "dense", "sparse"):
        response = pipeline.query("What vector database does Mind use?", search_mode=mode)  # type: ignore[arg-type]
        assert "Qdrant" in response.answer
        assert response.model == "openai/gpt-4o-mini"
        assert len(response.sources) == 1
        assert response.sources[0].section_path == "Mind Guide > Configuration"
        assert response.usage["total_tokens"] == 65

    stats = pipeline.stats()
    assert stats["indexed_tokens"] > 0
    assert stats["queries_run"] == 3
    assert stats["llm_prompt_tokens"] == 150
    assert stats["llm_completion_tokens"] == 45
    assert stats["llm_total_tokens"] == 195
    assert stats["avg_retrieval_ms"] >= 0.0
    assert stats["avg_generation_ms"] >= 0.0


def test_ingestion_idempotency_skip_and_delete_before_upsert(tmp_path: Path) -> None:
    from mind.llm.openrouter import OpenRouterClient

    # Verify timeout and max_retries wiring on OpenRouterClient
    llm_client = OpenRouterClient(api_key="test-key", timeout=45.0, max_retries=5)
    assert llm_client.client.timeout == 45.0
    assert llm_client.client.max_retries == 5

    doc_file = tmp_path / "notes.md"
    doc_file.write_text("v1 content", encoding="utf-8")

    class _SwitchableParser:
        def __init__(self) -> None:
            self.calls = 0
            self.elements = [
                DocumentElement(content="Section A", element_type="heading", headings=["A"]),
                DocumentElement(content="First section content.", element_type="text", headings=["A"]),
                DocumentElement(content="Section B", element_type="heading", headings=["B"]),
                DocumentElement(content="Second section content.", element_type="text", headings=["B"]),
            ]

        def parse(self, source: str | Path) -> ParsedDocument:
            self.calls += 1
            from mind.ingestion.parser import compute_doc_id

            p = Path(source)
            return ParsedDocument(
                metadata=DocumentMetadata(
                    doc_id=compute_doc_id(str(p.resolve()), path=p),
                    source=str(p.resolve()),
                    filename=p.name,
                    file_type="md",
                    title="Notes",
                    page_count=1,
                ),
                elements=list(self.elements),
            )

    parser = _SwitchableParser()
    store = QdrantVectorStore(collection_name="test_idem", vector_size=1024, in_memory=True)
    pipeline = MindPipeline(
        settings=Settings(_env_file=None),
        parser=parser,  # type: ignore[arg-type]
        chunker=RecursiveTokenChunker(chunk_size=500, chunk_overlap=75, min_chunk_tokens=0),
        embedder=_FakeEmbedder(),
        vectorstore=store,
        llm=_FakeLLM(),
    )

    # First ingest: 2 chunks indexed
    s1 = pipeline.ingest_file(doc_file)
    assert s1["status"] == "indexed"
    assert s1["chunks"] == 2
    assert store.stats()["points_count"] == 2
    assert parser.calls == 1

    # Second ingest of unchanged file: skipped without calling parser again
    s2 = pipeline.ingest_file(doc_file)
    assert s2["skipped"] is True
    assert s2["status"] == "skipped"
    assert parser.calls == 1
    assert store.stats()["points_count"] == 2

    # File changes & shrinks to 1 chunk: stale chunk from v1 must be deleted before upsert
    doc_file.write_text("v2 shorter content", encoding="utf-8")
    parser.elements = [
        DocumentElement(content="Section A", element_type="heading", headings=["A"]),
        DocumentElement(content="Only one section now.", element_type="text", headings=["A"]),
    ]
    s3 = pipeline.ingest_file(doc_file)
    assert s3["status"] == "indexed"
    assert s3["chunks"] == 1
    assert parser.calls == 2
    assert store.stats()["points_count"] == 1


def test_ingest_directory_isolates_per_file_errors(tmp_path: Path) -> None:
    good = tmp_path / "good.md"
    bad = tmp_path / "bad.md"
    good.write_text("ok", encoding="utf-8")
    bad.write_text("corrupt", encoding="utf-8")

    class _FlakyParser:
        def parse(self, source: str | Path) -> ParsedDocument:
            if Path(source).name == "bad.md":
                raise RuntimeError("corrupt file")
            parsed = _FakeParser().parse(source)
            parsed.metadata.filename = Path(source).name
            return parsed

    store = QdrantVectorStore(collection_name="test_dir_err", vector_size=1024, in_memory=True)
    pipeline = MindPipeline(
        settings=Settings(_env_file=None),
        parser=_FlakyParser(),  # type: ignore[arg-type]
        chunker=RecursiveTokenChunker(chunk_size=500, chunk_overlap=75, min_chunk_tokens=0),
        embedder=_FakeEmbedder(),
        vectorstore=store,
        llm=_FakeLLM(),
    )

    summaries = pipeline.ingest_directory(tmp_path)
    assert len(summaries) == 2
    by_name = {s["filename"]: s for s in summaries}
    assert by_name["bad.md"]["status"].startswith("error:")
    assert by_name["good.md"]["status"] == "indexed"
    assert store.stats()["points_count"] == 1


def test_reingest_failure_keeps_previous_version(tmp_path: Path) -> None:
    """If embedding crashes mid re-ingest, the previously indexed version must survive."""
    import pytest

    from mind.ingestion.parser import compute_doc_id

    doc_file = tmp_path / "book.md"
    doc_file.write_text("v1", encoding="utf-8")

    class _FileParser:
        def parse(self, source: str | Path) -> ParsedDocument:
            p = Path(source)
            return ParsedDocument(
                metadata=DocumentMetadata(
                    doc_id=compute_doc_id(str(p.resolve()), path=p),
                    source=str(p.resolve()),
                    filename=p.name,
                    file_type="md",
                    title="Book",
                ),
                elements=[
                    DocumentElement(
                        content=f"{p.read_text(encoding='utf-8')} content about nutrition.",
                        element_type="text",
                        headings=["Intro"],
                    )
                ],
            )

    class _FlakyEmbedder(_FakeEmbedder):
        fail = False

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            if self.fail:
                raise RuntimeError("simulated crash during embedding")
            return super().embed_documents(texts)

    embedder = _FlakyEmbedder()
    store = QdrantVectorStore(collection_name="test_crash", vector_size=1024, in_memory=True)
    pipeline = MindPipeline(
        settings=Settings(_env_file=None),
        parser=_FileParser(),  # type: ignore[arg-type]
        chunker=RecursiveTokenChunker(chunk_size=500, chunk_overlap=75, min_chunk_tokens=0),
        embedder=embedder,
        vectorstore=store,
        llm=_FakeLLM(),
    )

    pipeline.ingest_file(doc_file)
    original_ids = {c["id"] for c in store.get_chunks(limit=100)}
    assert len(original_ids) == 1

    # File changes, then embedding crashes: old version must still be fully indexed.
    doc_file.write_text("v2", encoding="utf-8")
    embedder.fail = True
    with pytest.raises(RuntimeError):
        pipeline.ingest_file(doc_file)
    assert {c["id"] for c in store.get_chunks(limit=100)} == original_ids

    # Retry succeeds: new version replaces old one with no leftovers.
    embedder.fail = False
    assert pipeline.ingest_file(doc_file)["status"] == "indexed"
    new_ids = {c["id"] for c in store.get_chunks(limit=100)}
    assert len(new_ids) == 1
    assert new_ids != original_ids
