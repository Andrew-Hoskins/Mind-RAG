"""Recursive token-aware chunking using LangChain's RecursiveCharacterTextSplitter + tiktoken."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import Any

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

from mind.models import DocumentChunk, DocumentElement, ElementType, ParsedDocument

_TABLE_CAPTION_RE = re.compile(r"^table\s+\d+", re.IGNORECASE)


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

    Also attaches table captions directly to their tables and merges tiny non-table fragments
    (< `min_chunk_tokens`, default 50) into an adjacent chunk so orphan 5–10 token fragments
    cannot pollute semantic search results.
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 75,
        min_chunk_tokens: int = 50,
        encoding_name: str = "cl100k_base",
        separators: list[str] | None = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        if min_chunk_tokens < 0 or min_chunk_tokens >= chunk_size:
            raise ValueError("min_chunk_tokens must be >= 0 and < chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_tokens = min_chunk_tokens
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

    def _is_table_caption(self, elem: DocumentElement, content: str) -> bool:
        """Return True if an element looks like a table caption (caption label or 'Table N...')."""
        if elem.element_type == "caption":
            return True
        if elem.element_type == "text" and _TABLE_CAPTION_RE.match(content):
            return self.count_tokens(content) <= max(self.min_chunk_tokens, 60)
        return False

    @staticmethod
    def _next_non_heading_type(elements: list[DocumentElement], start: int) -> ElementType | None:
        """Look ahead past headings/empty items to see what element type comes next."""
        for nxt in elements[start:]:
            if not nxt.content.strip():
                continue
            if nxt.element_type == "heading":
                continue
            return nxt.element_type
        return None

    def _group_elements(self, elements: list[DocumentElement]) -> list[_SectionBlock]:
        """Group consecutive prose elements under the same heading path while isolating tables.

        Table captions immediately preceding (or following) a table are attached directly to that
        table's block instead of becoming tiny standalone chunks.
        """
        blocks: list[_SectionBlock] = []
        current_prose: _SectionBlock | None = None
        pending_table_captions: list[tuple[str, list[int]]] = []

        for idx, elem in enumerate(elements):
            content = elem.content.strip()
            if not content:
                continue

            if elem.element_type == "heading":
                # Flush active prose block when entering a new heading section
                if current_prose is not None and current_prose.parts:
                    blocks.append(current_prose)
                    current_prose = None
                continue

            # Attach caption directly to an upcoming table (or immediately preceding table)
            if self._is_table_caption(elem, content):
                next_type = self._next_non_heading_type(elements, idx + 1)
                if next_type == "table":
                    pending_table_captions.append((content, list(elem.page_numbers)))
                    continue
                if (
                    elem.element_type == "caption"
                    and current_prose is None
                    and blocks
                    and blocks[-1].element_type == "table"
                ):
                    blocks[-1].parts.append(content)
                    blocks[-1].page_numbers.update(elem.page_numbers)
                    continue

            if elem.element_type == "table":
                if current_prose is not None and current_prose.parts:
                    blocks.append(current_prose)
                    current_prose = None
                table_parts: list[str] = []
                table_pages: set[int] = set(elem.page_numbers)
                if pending_table_captions:
                    for cap_text, cap_pages in pending_table_captions:
                        table_parts.append(cap_text)
                        table_pages.update(cap_pages)
                    pending_table_captions.clear()
                table_parts.append(content)
                blocks.append(
                    _SectionBlock(
                        element_type="table",
                        headings=list(elem.headings),
                        parts=table_parts,
                        page_numbers=table_pages,
                        extra=dict(elem.extra),
                    )
                )
                continue

            # Prose / list_item / code / non-table caption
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

        # If a trailing caption had no following table, keep it as a prose block so nothing is lost
        if pending_table_captions:
            blocks.append(
                _SectionBlock(
                    element_type="text",
                    headings=[],
                    parts=[c for c, _ in pending_table_captions],
                    page_numbers={p for _, ps in pending_table_captions for p in ps},
                )
            )

        return blocks

    def _merge_small_chunks(self, chunks: list[DocumentChunk]) -> list[DocumentChunk]:
        """Merge non-table chunks smaller than `min_chunk_tokens` into an adjacent chunk.

        Prefers merging forward into the next chunk (ideal for short lead-ins or section stubs);
        falls back to merging backward into the previous non-table chunk when at the end or when
        merging forward would exceed `chunk_size`. Tables are never absorbed into prose chunks.
        """
        if self.min_chunk_tokens <= 0 or len(chunks) <= 1:
            return chunks

        merged: list[DocumentChunk] = []
        i = 0
        while i < len(chunks):
            current = chunks[i]
            is_tiny_prose = (
                current.element_type != "table" and current.token_count < self.min_chunk_tokens
            )
            if not is_tiny_prose:
                merged.append(current)
                i += 1
                continue

            # Try merging forward into the next chunk
            if i + 1 < len(chunks):
                nxt = chunks[i + 1]
                combined_text = f"{current.text}\n\n{nxt.text}"
                combined_tokens = self.count_tokens(combined_text)
                if combined_tokens <= self.chunk_size:
                    chunks[i + 1] = nxt.model_copy(
                        update={
                            "text": combined_text,
                            "token_count": combined_tokens,
                            "page_numbers": sorted(
                                set(current.page_numbers) | set(nxt.page_numbers)
                            ),
                        }
                    )
                    i += 1
                    continue

            # Otherwise try merging backward into the previous non-table chunk
            if merged and merged[-1].element_type != "table":
                prev = merged[-1]
                combined_text = f"{prev.text}\n\n{current.text}"
                combined_tokens = self.count_tokens(combined_text)
                if combined_tokens <= self.chunk_size:
                    merged[-1] = prev.model_copy(
                        update={
                            "text": combined_text,
                            "token_count": combined_tokens,
                            "page_numbers": sorted(
                                set(prev.page_numbers) | set(current.page_numbers)
                            ),
                        }
                    )
                    i += 1
                    continue

            # Couldn't merge without exceeding chunk_size: keep as-is
            merged.append(current)
            i += 1

        return merged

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
                chunks.append(
                    DocumentChunk(
                        chunk_id="",
                        doc_id=meta.doc_id,
                        text=cleaned,
                        token_count=self.count_tokens(cleaned),
                        chunk_index=0,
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

        chunks = self._merge_small_chunks(chunks)

        # Assign final sequential indices, totals, and deterministic UUID5 chunk IDs
        total = len(chunks)
        for idx, chunk in enumerate(chunks):
            chunk.chunk_index = idx
            chunk.total_chunks = total
            chunk.chunk_id = str(
                uuid.uuid5(uuid.NAMESPACE_URL, f"mind://chunk/{meta.doc_id}/{idx}")
            )

        return chunks
