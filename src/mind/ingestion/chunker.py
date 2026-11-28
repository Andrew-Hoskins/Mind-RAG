"""Recursive token-aware chunking using LangChain's RecursiveCharacterTextSplitter + tiktoken."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

from mind.models import DocumentChunk, DocumentElement, ElementType, ParsedDocument


@dataclass
class _SectionBlock:
    """Grouped document elements sharing a heading context before token splitting."""

    element_type: ElementType
    headings: list[str]
    parts: list[str] = field(default_factory=list)
    page_numbers: set[int] = field(default_factory=set)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n\n".join(self.parts).strip()


class RecursiveTokenChunker:
    """Split ParsedDocuments into token-bounded chunks while preserving structural metadata.

    Defaults to 500 tokens per chunk with 15% overlap (75 tokens) using tiktoken (`cl100k_base`)
    via LangChain's `RecursiveCharacterTextSplitter.from_tiktoken_encoder`.
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 75,
        encoding_name: str = "cl100k_base",
        separators: list[str] | None = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoding_name = encoding_name
        self._encoding = tiktoken.get_encoding(encoding_name)
        self._splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name=encoding_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators or ["\n\n", "\n", ". ", " ", ""],
        )

    def count_tokens(self, text: str) -> int:
        """Count exact tokens using the configured tiktoken encoding."""
        return len(self._encoding.encode(text, disallowed_special=()))

    def _group_elements(self, elements: list[DocumentElement]) -> list[_SectionBlock]:
        """Group consecutive prose elements under the same heading path while isolating tables."""
        blocks: list[_SectionBlock] = []
        current_prose: _SectionBlock | None = None

        for elem in elements:
            content = elem.content.strip()
            if not content:
                continue

            if elem.element_type == "heading":
                # Flush active prose block when entering a new heading section
                if current_prose is not None and current_prose.parts:
                    blocks.append(current_prose)
                    current_prose = None
                continue

            if elem.element_type == "table":
                if current_prose is not None and current_prose.parts:
                    blocks.append(current_prose)
                    current_prose = None
                blocks.append(
                    _SectionBlock(
                        element_type="table",
                        headings=list(elem.headings),
                        parts=[content],
                        page_numbers=set(elem.page_numbers),
                        extra=dict(elem.extra),
                    )
                )
                continue

            # Prose / list_item / code / caption
            if current_prose is None or current_prose.headings != elem.headings:
                if current_prose is not None and current_prose.parts:
                    blocks.append(current_prose)
                current_prose = _SectionBlock(
                    element_type="text",
                    headings=list(elem.headings),
                )

            prefix = "- " if elem.element_type == "list_item" and not content.startswith("-") else ""
            current_prose.parts.append(f"{prefix}{content}")
            current_prose.page_numbers.update(elem.page_numbers)

        if current_prose is not None and current_prose.parts:
            blocks.append(current_prose)

        return blocks

    def chunk_document(self, parsed: ParsedDocument) -> list[DocumentChunk]:
        """Split a ParsedDocument into metadata-rich DocumentChunks."""
        blocks = self._group_elements(parsed.elements)

        # Fallback to full_markdown if elements list was empty
        if not blocks and parsed.full_markdown.strip():
            blocks = [
                _SectionBlock(
                    element_type="text",
                    headings=[],
                    parts=[parsed.full_markdown.strip()],
                )
            ]

        chunks: list[DocumentChunk] = []
        meta = parsed.metadata

        for block in blocks:
            raw_text = block.text
            if not raw_text:
                continue

            pieces = self._splitter.split_text(raw_text)
            section_path = " > ".join(block.headings)
            sorted_pages = sorted(block.page_numbers)

            for piece in pieces:
                cleaned = piece.strip()
                if not cleaned:
                    continue
                chunk_index = len(chunks)
                chunk_id = str(
                    uuid.uuid5(uuid.NAMESPACE_URL, f"mind://chunk/{meta.doc_id}/{chunk_index}")
                )
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        doc_id=meta.doc_id,
                        text=cleaned,
                        token_count=self.count_tokens(cleaned),
                        chunk_index=chunk_index,
                        element_type=block.element_type,
                        headings=list(block.headings),
                        section_path=section_path,
                        page_numbers=sorted_pages,
                        source=meta.source,
                        filename=meta.filename,
                        file_type=meta.file_type,
                        title=meta.title,
                        ingested_at=meta.ingested_at,
                        extra=dict(block.extra),
                    )
                )

        total = len(chunks)
        for chunk in chunks:
            chunk.total_chunks = total

        return chunks
