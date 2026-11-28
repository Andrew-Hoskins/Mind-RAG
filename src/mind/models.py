"""Core data models for Mind RAG pipeline."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

ElementType = Literal["text", "heading", "table", "list_item", "code", "caption", "other"]
SearchMode = Literal["hybrid", "dense", "sparse"]


class DocumentElement(BaseModel):
    """A structured element extracted from a document by Docling."""

    content: str
    element_type: ElementType = "text"
    headings: list[str] = Field(
        default_factory=list,
        description="Active heading hierarchy path at this element",
    )
    page_numbers: list[int] = Field(
        default_factory=list,
        description="1-based page number(s) where this element appears",
    )
    bbox: dict[str, float] | None = Field(
        default=None,
        description="Optional bounding box coordinates on the page",
    )
    extra: dict[str, Any] = Field(
        default_factory=dict,
        description="Element-specific metadata (e.g., table dimensions, heading level)",
    )

    @property
    def section_path(self) -> str:
        """Return a human-readable heading breadcrumb."""
        return " > ".join(self.headings) if self.headings else ""


class DocumentMetadata(BaseModel):
    """Document-level metadata preserved through chunking and vector indexing."""

    doc_id: str
    source: str
    filename: str
    file_type: str
    title: str = ""
    page_count: int = 0
    table_count: int = 0
    heading_count: int = 0
    ingested_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    extra: dict[str, Any] = Field(default_factory=dict)


class ParsedDocument(BaseModel):
    """Full structured output of Docling document parsing."""

    metadata: DocumentMetadata
    elements: list[DocumentElement] = Field(default_factory=list)
    full_markdown: str = ""


class DocumentChunk(BaseModel):
    """A token-bounded chunk ready for embedding and storage in Qdrant."""

    chunk_id: str
    doc_id: str
    text: str
    token_count: int
    chunk_index: int
    total_chunks: int = 0
    element_type: ElementType = "text"
    headings: list[str] = Field(default_factory=list)
    section_path: str = ""
    page_numbers: list[int] = Field(default_factory=list)
    source: str = ""
    filename: str = ""
    file_type: str = ""
    title: str = ""
    ingested_at: str = ""
    extra: dict[str, Any] = Field(default_factory=dict)

    @property
    def contextual_text(self) -> str:
        """Return text prefixed with section_path for richer dense/BM25 indexing."""
        return f"{self.section_path}\n{self.text}" if self.section_path else self.text

    def to_payload(self) -> dict[str, Any]:
        """Serialize chunk into a flat Qdrant payload dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "text": self.text,
            "token_count": self.token_count,
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks,
            "element_type": self.element_type,
            "headings": self.headings,
            "section_path": self.section_path,
            "page_numbers": self.page_numbers,
            "source": self.source,
            "filename": self.filename,
            "file_type": self.file_type,
            "title": self.title,
            "ingested_at": self.ingested_at,
            "extra": self.extra,
        }


class SearchResult(BaseModel):
    """A single retrieved chunk with similarity score from Qdrant."""

    chunk_id: str
    doc_id: str
    score: float
    text: str
    filename: str = ""
    source: str = ""
    section_path: str = ""
    headings: list[str] = Field(default_factory=list)
    page_numbers: list[int] = Field(default_factory=list)
    element_type: str = "text"
    token_count: int = 0
    chunk_index: int = 0
    extra: dict[str, Any] = Field(default_factory=dict)

    @property
    def contextual_text(self) -> str:
        """Return text prefixed with section_path for cross-encoder reranking and eval matching."""
        return f"{self.section_path}\n{self.text}" if self.section_path else self.text


class RAGResponse(BaseModel):
    """Final answer returned by the Mind RAG pipeline."""

    question: str
    answer: str
    model: str
    sources: list[SearchResult] = Field(default_factory=list)
    usage: dict[str, int] = Field(default_factory=dict)
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
