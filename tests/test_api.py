"""Comprehensive tests for Mind FastAPI endpoints, SSE streaming, query rewriting, and audit logging."""

from __future__ import annotations

import json
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from mind.api.app import create_app
from mind.audit import AuditLogger
from mind.cli import app as cli_app
from mind.config import Settings
from mind.ingestion.chunker import RecursiveTokenChunker
from mind.llm.openrouter import OpenRouterClient
from mind.models import DocumentElement, DocumentMetadata, ParsedDocument, SearchResult
from mind.pipeline import MindPipeline
from mind.vectorstore.qdrant import QdrantVectorStore


class _FakeEmbedder:
    dimension = 1024

    def _encode(self, text: str) -> list[float]:
        lower = text.lower()
        vec = [0.0] * 1024
        vec[0] = 1.0 if ("protein" in lower or "amino" in lower) else 0.2
        vec[1] = 1.0 if ("vitamin" in lower or "calcium" in lower) else 0.2
        vec[2] = 0.5
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


class _FakeReranker:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def rerank(
        self, query: str, results: list[SearchResult], top_k: int | None = None
    ) -> list[SearchResult]:
        self.calls.append((query, len(results)))
        reranked = list(reversed(results))
        if top_k is not None:
            reranked = reranked[:top_k]
        return [r.model_copy(update={"score": 0.99 - i * 0.05}) for i, r in enumerate(reranked)]


class _FakeStreamingLLM:
    def __init__(self, fail_stream: bool = False) -> None:
        self.fail_stream = fail_stream
        self.rewrite_calls: list[tuple[str, list[dict[str, str]]]] = []
        self.generate_calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []

    def rewrite_query(
        self,
        question: str,
        history: list[dict[str, str]],
        model: str | None = None,
    ) -> str:
        self.rewrite_calls.append((question, list(history)))
        if "they" in question.lower() or "it" in question.lower():
            return "daily protein intake requirements and amino acids"
        return question

    def generate(
        self,
        question: str,
        contexts: list[SearchResult],
        model: str | None = None,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> tuple[str, str, dict[str, int]]:
        self.generate_calls.append(
            {"question": question, "contexts": contexts, "history": history}
        )
        return (
            f"Grounded answer for '{question}' using [1] ({len(contexts)} sources).",
            model or "openai/gpt-4o-mini",
            {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
        )

    def generate_stream(
        self,
        question: str,
        contexts: list[SearchResult],
        model: str | None = None,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> Generator[str, None, tuple[str, dict[str, int]]]:
        self.stream_calls.append(
            {"question": question, "contexts": contexts, "history": history}
        )
        if self.fail_stream:
            raise RuntimeError("Simulated OpenRouter stream outage")
        yield "Protein provides "
        yield "essential amino acids [1]."
        return (
            model or "openai/gpt-4o-mini",
            {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
        )


class _MultiDocParser:
    def __init__(self, docs: dict[str, ParsedDocument]) -> None:
        self._docs = docs

    def parse(self, source: str | Path) -> ParsedDocument:
        return self._docs[str(source)]


def _build_test_pipeline(
    tmp_path: Path,
    *,
    enable_query_rewrite: bool = True,
    fail_stream: bool = False,
) -> tuple[MindPipeline, _FakeStreamingLLM, _FakeReranker, AuditLogger]:
    docs = {
        "nutrition.pdf": ParsedDocument(
            metadata=DocumentMetadata(
                doc_id="doc-nutrition",
                source="nutrition.pdf",
                filename="nutrition.pdf",
                file_type="pdf",
                title="Human Nutrition",
                page_count=12,
                heading_count=2,
                table_count=0,
            ),
            elements=[
                DocumentElement(
                    content="Macronutrients",
                    element_type="heading",
                    headings=["Chapter 6: Proteins", "Macronutrients"],
                    page_numbers=[10],
                ),
                DocumentElement(
                    content="Proteins supply essential amino acids needed for tissue repair and daily intake is 0.8 g/kg.",
                    element_type="text",
                    headings=["Chapter 6: Proteins", "Macronutrients"],
                    page_numbers=[10, 11],
                ),
                DocumentElement(
                    content="Minerals",
                    element_type="heading",
                    headings=["Chapter 9: Minerals", "Calcium"],
                    page_numbers=[45],
                ),
                DocumentElement(
                    content="Vitamin D enhances intestinal calcium absorption for bone density.",
                    element_type="text",
                    headings=["Chapter 9: Minerals", "Calcium"],
                    page_numbers=[45],
                ),
            ],
        ),
        "notes.md": ParsedDocument(
            metadata=DocumentMetadata(
                doc_id="doc-notes",
                source="notes.md",
                filename="notes.md",
                file_type="md",
                title="Lab Notes",
                page_count=1,
                heading_count=1,
                table_count=0,
            ),
            elements=[
                DocumentElement(
                    content="Overview",
                    element_type="heading",
                    headings=["Lab Notes", "Overview"],
                    page_numbers=[1],
                ),
                DocumentElement(
                    content="Hydration and electrolyte balance support endurance exercise.",
                    element_type="text",
                    headings=["Lab Notes", "Overview"],
                    page_numbers=[1],
                ),
            ],
        ),
    }

    settings = Settings(
        _env_file=None,
        audit_log_path=tmp_path / "audit_log.jsonl",
        enable_query_rewrite=enable_query_rewrite,
    )
    store = QdrantVectorStore(collection_name="test_api_docs", vector_size=1024, in_memory=True)
    llm = _FakeStreamingLLM(fail_stream=fail_stream)
    reranker = _FakeReranker()
    pipeline = MindPipeline(
        settings=settings,
        parser=_MultiDocParser(docs),  # type: ignore[arg-type]
        chunker=RecursiveTokenChunker(chunk_size=500, chunk_overlap=75, min_chunk_tokens=0),
        embedder=_FakeEmbedder(),
        reranker=reranker,
        vectorstore=store,
        llm=llm,
    )
    pipeline.ingest_file("nutrition.pdf")
    pipeline.ingest_file("notes.md")
    audit_logger = AuditLogger(settings.audit_log_path)
    return pipeline, llm, reranker, audit_logger


def _parse_named_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_line = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_line = line.split(":", 1)[1].strip()
        if event_name and data_line:
            events.append((event_name, json.loads(data_line)))
    return events


def test_health_files_static_and_cors(tmp_path: Path) -> None:
    pipeline, _, _, audit_logger = _build_test_pipeline(tmp_path)

    data_dir = tmp_path / "Data"
    data_dir.mkdir()
    (data_dir / "nutrition.pdf").write_bytes(b"%PDF-1.4")
    (data_dir / "unindexed.pdf").write_bytes(b"%PDF-1.4")
    (data_dir / "audit_log.jsonl").write_text("{}\n", encoding="utf-8")
    qdrant_subdir = data_dir / "qdrant"
    qdrant_subdir.mkdir()
    (qdrant_subdir / "ignored.md").write_text("internal", encoding="utf-8")

    web_dir = tmp_path / "web"
    web_dir.mkdir()
    (web_dir / "index.html").write_text("<html><body>Mind UI</body></html>", encoding="utf-8")
    (web_dir / "styles.css").write_text("body { color: #fff; }", encoding="utf-8")

    app = create_app(
        pipeline=pipeline,
        audit_logger=audit_logger,
        data_dir=data_dir,
        eval_cache_path=tmp_path / "last_eval.json",
        web_dir=web_dir,
    )

    with TestClient(app) as client:
        # Static UI & root HTML
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "Mind UI" in root_resp.text
        assert root_resp.headers.get("cache-control") == "no-cache"

        css_resp = client.get("/static/styles.css")
        assert css_resp.status_code == 200
        assert "color: #fff" in css_resp.text

        # CORS header present for local/Open WebUI origin (and not wildcard *)
        cors_resp = client.get("/api/health", headers={"Origin": "http://localhost:3000"})
        assert cors_resp.status_code == 200
        assert cors_resp.headers.get("access-control-allow-origin") == "http://localhost:3000"
        assert cors_resp.json() == {
            "status": "ok",
            "collection": "test_api_docs",
            "points_count": 3,
        }

        # GET /api/files merges Qdrant payloads + Data directory
        files_resp = client.get("/api/files")
        assert files_resp.status_code == 200
        payload = files_resp.json()
        assert payload["total_files"] == 3

        by_name = {f["filename"]: f for f in payload["files"]}
        assert set(by_name.keys()) == {"nutrition.pdf", "notes.md", "unindexed.pdf"}

        nut = by_name["nutrition.pdf"]
        assert nut["chunks"] == 2
        assert nut["tokens"] > 0
        assert nut["pages"] == [10, 11, 45]
        assert nut["sections"] == ["Chapter 6: Proteins", "Chapter 9: Minerals"]
        assert nut["indexed"] is True
        assert nut["in_data_dir"] is True

        notes = by_name["notes.md"]
        assert notes["indexed"] is True
        assert notes["in_data_dir"] is False

        unindexed = by_name["unindexed.pdf"]
        assert unindexed["chunks"] == 0
        assert unindexed["tokens"] == 0
        assert unindexed["pages"] == []
        assert unindexed["sections"] == []
        assert unindexed["indexed"] is False
        assert unindexed["in_data_dir"] is True


def test_chat_stream_sse_query_rewrite_and_audit(tmp_path: Path) -> None:
    pipeline, llm, _, audit_logger = _build_test_pipeline(tmp_path)
    app = create_app(
        pipeline=pipeline,
        audit_logger=audit_logger,
        data_dir=tmp_path / "Data",
        eval_cache_path=tmp_path / "last_eval.json",
    )

    with TestClient(app) as client:
        # Single-turn request: no query rewriting
        resp1 = client.post(
            "/api/chat/stream",
            json={
                "messages": [{"role": "user", "content": "What do proteins supply?"}],
                "filename": "nutrition.pdf",
                "search_mode": "hybrid",
                "rerank": False,
                "top_k": 3,
                "user": "alice",
            },
        )
        assert resp1.status_code == 200
        assert "text/event-stream" in resp1.headers["content-type"]

        events1 = _parse_named_sse(resp1.text)
        event_names = [name for name, _ in events1]
        assert event_names[0] == "meta"
        assert event_names[-1] == "done"
        assert "token" in event_names

        meta1 = events1[0][1]
        assert meta1["rewritten_query"] is None
        assert meta1["search_mode"] == "hybrid"
        assert meta1["rerank"] is False
        assert meta1["retrieval_ms"] >= 0.0
        assert len(meta1["sources"]) >= 1
        assert all(s["filename"] == "nutrition.pdf" for s in meta1["sources"])
        assert set(meta1["sources"][0].keys()) == {
            "filename",
            "section_path",
            "page_numbers",
            "element_type",
            "score",
            "text",
        }

        deltas = "".join(data["delta"] for name, data in events1 if name == "token")
        done1 = events1[-1][1]
        assert deltas == "Protein provides essential amino acids [1]."
        assert done1["answer"] == deltas
        assert done1["model"] == "openai/gpt-4o-mini"
        assert done1["usage"] == {
            "prompt_tokens": 100,
            "completion_tokens": 25,
            "total_tokens": 125,
        }
        assert done1["cited_files"] == ["nutrition.pdf"]
        assert len(llm.rewrite_calls) == 0

        # Multi-turn follow-up: triggers query rewriting
        resp2 = client.post(
            "/api/chat/stream",
            json={
                "messages": [
                    {"role": "user", "content": "Tell me about proteins."},
                    {"role": "assistant", "content": "Proteins supply essential amino acids."},
                    {"role": "user", "content": "How much of it do we need daily?"},
                ],
                "filename": None,
                "search_mode": "hybrid",
                "rerank": True,
                "top_k": 2,
                "user": "bob",
            },
        )
        assert resp2.status_code == 200
        events2 = _parse_named_sse(resp2.text)
        meta2 = events2[0][1]
        assert meta2["rewritten_query"] == "daily protein intake requirements and amino acids"
        assert meta2["rerank"] is True
        assert len(llm.rewrite_calls) == 1

        # Verify JSONL audit log entries on disk & in /api/stats
        recent = audit_logger.read_recent(limit=10)
        assert len(recent) == 2
        assert recent[0]["user"] == "bob"
        assert recent[0]["original_query"] == "How much of it do we need daily?"
        assert recent[0]["rewritten_query"] == "daily protein intake requirements and amino acids"
        assert recent[0]["rerank"] is True
        assert recent[0]["cited_files"][0]["filename"] in {"nutrition.pdf", "notes.md"}
        assert "timestamp" in recent[0]
        assert recent[1]["user"] == "alice"
        assert recent[1]["rewritten_query"] is None

        stats_resp = client.get("/api/stats")
        assert stats_resp.status_code == 200
        stats = stats_resp.json()
        assert stats["queries_run"] == 2
        assert stats["llm_total_tokens"] == 250
        assert stats["eval_metrics"] is None
        assert len(stats["recent_audit"]) == 2


def test_chat_stream_error_event(tmp_path: Path) -> None:
    pipeline, _, _, audit_logger = _build_test_pipeline(tmp_path, fail_stream=True)
    app = create_app(
        pipeline=pipeline,
        audit_logger=audit_logger,
        data_dir=tmp_path / "Data",
        eval_cache_path=tmp_path / "last_eval.json",
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/chat/stream",
            json={"messages": [{"role": "user", "content": "What is protein?"}]},
        )
        assert resp.status_code == 200
        events = _parse_named_sse(resp.text)
        assert events[-1][0] == "error"
        assert "Simulated OpenRouter stream outage" in events[-1][1]["message"]


def test_openai_models_and_chat_completions_non_stream_and_stream(tmp_path: Path) -> None:
    pipeline, llm, reranker, audit_logger = _build_test_pipeline(tmp_path)
    app = create_app(
        pipeline=pipeline,
        audit_logger=audit_logger,
        data_dir=tmp_path / "Data",
        eval_cache_path=tmp_path / "last_eval.json",
    )

    with TestClient(app) as client:
        # GET /v1/models
        models_resp = client.get("/v1/models")
        assert models_resp.status_code == 200
        assert models_resp.json() == {
            "object": "list",
            "data": [
                {"id": "mind-rag", "object": "model", "owned_by": "mind"},
                {"id": "mind-rag-rerank", "object": "model", "owned_by": "mind"},
                {"id": "mind-rag-sparse", "object": "model", "owned_by": "mind"},
            ],
        }

        # Non-streaming with mind-rag-rerank + multi-turn rewrite + multipart content
        non_stream = client.post(
            "/v1/chat/completions",
            json={
                "model": "mind-rag-rerank",
                "stream": False,
                "user": "openwebui-user-1",
                "messages": [
                    {"role": "user", "content": "What is protein?"},
                    {"role": "assistant", "content": "Protein provides amino acids."},
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": "How much of it daily?"}],
                    },
                ],
            },
        )
        assert non_stream.status_code == 200
        data = non_stream.json()
        assert data["object"] == "chat.completion"
        assert data["model"] == "mind-rag-rerank"
        content = data["choices"][0]["message"]["content"]
        assert "Grounded answer" in content
        assert "**Sources:**" in content
        assert "`nutrition.pdf`" in content
        assert data["usage"]["total_tokens"] == 150
        assert len(reranker.calls) == 1
        assert len(llm.rewrite_calls) == 1

        # Streaming with mind-rag-sparse
        stream_resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "mind-rag-sparse",
                "stream": True,
                "user": "openwebui-user-2",
                "messages": [{"role": "user", "content": "Vitamin D calcium absorption"}],
            },
        )
        assert stream_resp.status_code == 200
        assert "text/event-stream" in stream_resp.headers["content-type"]

        raw_frames = [
            line[len("data:") :].strip()
            for line in stream_resp.text.splitlines()
            if line.startswith("data:")
        ]
        assert raw_frames[-1] == "[DONE]"
        chunks = [json.loads(frame) for frame in raw_frames[:-1]]
        assert all(c["object"] == "chat.completion.chunk" for c in chunks)
        assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"

        assembled = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        assert "Protein provides essential amino acids [1]." in assembled
        assert "**Sources:**" in assembled
        assert "`nutrition.pdf`" in assembled

        # Both OpenAI calls wrote audit log entries
        recent = audit_logger.read_recent(limit=10)
        assert len(recent) == 2
        assert recent[0]["user"] == "openwebui-user-2"
        assert recent[0]["search_mode"] == "sparse"
        assert recent[0]["rerank"] is False
        assert recent[1]["user"] == "openwebui-user-1"
        assert recent[1]["search_mode"] == "hybrid"
        assert recent[1]["rerank"] is True
        assert recent[1]["rewritten_query"] == "daily protein intake requirements and amino acids"


def test_eval_endpoint_and_disk_cache(tmp_path: Path) -> None:
    pipeline, _, _, audit_logger = _build_test_pipeline(tmp_path)
    dataset_path = tmp_path / "mini_eval.json"
    dataset_path.write_text(
        json.dumps(
            [
                {
                    "id": "q1",
                    "question": "protein amino acids daily intake",
                    "expected_pages": [10, 11],
                    "expected_keywords": ["protein", "amino"],
                    "expected_file": "nutrition.pdf",
                },
                {
                    "id": "q2",
                    "question": "vitamin D calcium absorption",
                    "expected_pages": [45],
                    "expected_keywords": ["vitamin", "calcium"],
                    "expected_file": "nutrition.pdf",
                },
            ]
        ),
        encoding="utf-8",
    )
    eval_cache = tmp_path / "last_eval.json"

    app = create_app(
        pipeline=pipeline,
        audit_logger=audit_logger,
        data_dir=tmp_path / "Data",
        eval_cache_path=eval_cache,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/eval",
            json={
                "mode": "hybrid",
                "rerank": False,
                "top_k": 3,
                "dataset": str(dataset_path),
            },
        )
        assert resp.status_code == 200
        result = resp.json()
        assert result["dataset"] == str(dataset_path)
        assert result["config"] == "hybrid"
        assert result["top_k"] == 3
        assert result["total_cases"] == 2
        assert result["hit_at_k"] == 1.0
        assert result["mrr_at_k"] > 0.0
        assert result["avg_keyword_recall"] == 1.0
        assert len(result["cases"]) == 2
        assert eval_cache.is_file()

        stats_resp = client.get("/api/stats")
        assert stats_resp.status_code == 200
        assert stats_resp.json()["eval_metrics"]["hit_at_k"] == 1.0

        # Missing dataset returns 404
        missing = client.post("/api/eval", json={"dataset": str(tmp_path / "nope.json")})
        assert missing.status_code == 404

    # Fresh app instance reloads cached eval from disk on startup
    app2 = create_app(
        pipeline=pipeline,
        audit_logger=audit_logger,
        data_dir=tmp_path / "Data",
        eval_cache_path=eval_cache,
    )
    with TestClient(app2) as client2:
        stats2 = client2.get("/api/stats").json()
        assert stats2["eval_metrics"] is not None
        assert stats2["eval_metrics"]["total_cases"] == 2


def test_openrouter_stream_and_rewrite_unit() -> None:
    client = OpenRouterClient(api_key="test-key", model="openai/gpt-4o-mini")

    class _FakeCompletions:
        def __init__(self) -> None:
            self.last_kwargs: dict[str, Any] = {}
            self.fail_rewrite = False

        def create(self, **kwargs: Any) -> Any:
            self.last_kwargs = kwargs
            if kwargs.get("stream"):
                return iter(
                    [
                        SimpleNamespace(
                            model="openai/gpt-4o-mini-2024",
                            choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello "))],
                            usage=None,
                        ),
                        SimpleNamespace(
                            model="openai/gpt-4o-mini-2024",
                            choices=[SimpleNamespace(delta=SimpleNamespace(content="world"))],
                            usage=None,
                        ),
                        SimpleNamespace(
                            model="openai/gpt-4o-mini-2024",
                            choices=[],
                            usage=SimpleNamespace(
                                prompt_tokens=40, completion_tokens=10, total_tokens=50
                            ),
                        ),
                    ]
                )
            if self.fail_rewrite:
                raise RuntimeError("network timeout")
            return SimpleNamespace(
                model="openai/gpt-4o-mini",
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content='"calcium absorption with vitamin D"')
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=20, completion_tokens=6, total_tokens=26),
            )

    fake_completions = _FakeCompletions()
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=fake_completions))  # type: ignore[assignment]

    ctx = [
        SearchResult(
            chunk_id="c1",
            doc_id="d1",
            score=0.9,
            text="Sample chunk text",
            filename="doc.pdf",
            page_numbers=[1],
        )
    ]

    # Stream generator yields deltas and returns (model, usage)
    gen = client.generate_stream("Say hello", ctx)
    deltas: list[str] = []
    try:
        while True:
            deltas.append(next(gen))
    except StopIteration as stop:
        model_used, usage = stop.value

    assert "".join(deltas) == "Hello world"
    assert model_used == "openai/gpt-4o-mini-2024"
    assert usage == {"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50}
    assert fake_completions.last_kwargs["stream"] is True

    # Rewrite with empty history short-circuits
    assert client.rewrite_query("Original?", []) == "Original?"

    # Rewrite strips surrounding quotes
    rewritten = client.rewrite_query(
        "What enhances it?",
        [{"role": "user", "content": "Tell me about calcium."}],
    )
    assert rewritten == "calcium absorption with vitamin D"

    # Rewrite falls back cleanly on error
    fake_completions.fail_rewrite = True
    assert (
        client.rewrite_query(
            "What enhances it?",
            [{"role": "user", "content": "Tell me about calcium."}],
        )
        == "What enhances it?"
    )


def test_audit_logger_handles_corrupt_lines_and_ordering(tmp_path: Path) -> None:
    log_path = tmp_path / "audit.jsonl"
    audit = AuditLogger(log_path)
    assert audit.read_recent() == []

    src = SearchResult(
        chunk_id="c1",
        doc_id="d1",
        score=0.81234,
        text="text",
        filename="book.pdf",
        section_path="Ch 1",
        page_numbers=[3, 4],
    )
    audit.log_query(
        user="u1",
        original_query="first",
        rewritten_query=None,
        search_mode="hybrid",
        rerank=False,
        sources=[src],
        model="m1",
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        retrieval_ms=12.34,
        generation_ms=45.67,
    )
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write("not valid json\n")
    audit.log_query(
        user="u2",
        original_query="second",
        rewritten_query="second rewritten",
        search_mode="sparse",
        rerank=True,
        sources=[src],
        model="m2",
        usage={"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
        retrieval_ms=8.1,
        generation_ms=30.2,
    )

    recent = audit.read_recent(limit=20)
    assert len(recent) == 2
    assert recent[0]["original_query"] == "second"
    assert recent[1]["original_query"] == "first"
    assert recent[0]["cited_files"] == [
        {"filename": "book.pdf", "pages": [3, 4], "section_path": "Ch 1", "score": 0.8123}
    ]


def test_cli_serve_command_help() -> None:
    runner = CliRunner()
    result = runner.invoke(cli_app, ["serve", "--help"])
    assert result.exit_code == 0
    assert "--host" in result.output
    assert "--port" in result.output
    assert "--reload" in result.output


def test_default_api_host_and_cors_restriction(tmp_path: Path) -> None:
    """Server defaults to 127.0.0.1 and CORS only allows configured local origins."""
    settings = Settings(_env_file=None)
    assert settings.api_host == "127.0.0.1"
    assert "*" not in settings.cors_origins_list
    assert "http://localhost:8000" in settings.cors_origins_list
    assert "http://localhost:3000" in settings.cors_origins_list

    pipeline, _, _, _ = _build_test_pipeline(tmp_path)
    app = create_app(
        pipeline=pipeline,
        settings=settings,
        audit_logger=AuditLogger(tmp_path / "audit.jsonl"),
        data_dir=tmp_path / "Data",
        eval_cache_path=tmp_path / "last_eval.json",
    )
    with TestClient(app) as client:
        allowed = client.get("/api/health", headers={"Origin": "http://localhost:3000"})
        assert allowed.status_code == 200
        assert allowed.headers.get("access-control-allow-origin") == "http://localhost:3000"

        blocked = client.get("/api/health", headers={"Origin": "https://evil.example"})
        assert blocked.status_code == 200
        assert "access-control-allow-origin" not in blocked.headers
