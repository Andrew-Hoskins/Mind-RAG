"""Docling-based document parser preserving structure, headings, tables, and page metadata."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Any

from mind.models import DocumentElement, DocumentMetadata, ElementType, ParsedDocument

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pdf",
        ".docx",
        ".pptx",
        ".xlsx",
        ".html",
        ".htm",
        ".md",
        ".markdown",
        ".asciidoc",
        ".adoc",
        ".png",
        ".jpg",
        ".jpeg",
        ".tiff",
        ".bmp",
    }
)


def _label_to_element_type(label: str) -> ElementType:
    """Map a Docling item label to a normalized Mind ElementType."""
    normalized = label.lower().replace("-", "_")
    if normalized in {"title", "section_header", "page_header"}:
        return "heading"
    if normalized == "table":
        return "table"
    if normalized == "list_item":
        return "list_item"
    if normalized == "code":
        return "code"
    if normalized == "caption":
        return "caption"
    if normalized in {"text", "paragraph", "footnote", "formula"}:
        return "text"
    return "other"


def _extract_provenance(item: Any) -> tuple[list[int], dict[str, float] | None]:
    """Extract sorted 1-based page numbers and first bounding box from Docling provenance."""
    prov_list = getattr(item, "prov", None) or []
    pages: set[int] = set()
    first_bbox: dict[str, float] | None = None

    for prov in prov_list:
        page_no = getattr(prov, "page_no", None)
        if isinstance(page_no, int):
            pages.add(page_no)
        if first_bbox is None:
            bbox = getattr(prov, "bbox", None)
            if bbox is not None:
                coords = {}
                for attr in ("l", "t", "r", "b"):
                    val = getattr(bbox, attr, None)
                    if val is not None:
                        coords[attr] = float(val)
                if coords:
                    first_bbox = coords

    return sorted(pages), first_bbox


def _export_table_markdown(item: Any, doc: Any) -> str:
    """Safely export a Docling TableItem to Markdown across Docling v2 minor versions."""
    export_fn = getattr(item, "export_to_markdown", None)
    if callable(export_fn):
        try:
            return str(export_fn(doc=doc)).strip()
        except TypeError:
            return str(export_fn()).strip()
    return str(getattr(item, "text", "") or "").strip()


def compute_doc_id(
    source: str,
    path: Path | None = None,
    page_range: tuple[int, int] | None = None,
) -> str:
    """Generate a deterministic UUID5 document ID (content-hashed for local files)."""
    if path is not None and path.is_file():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        seed = f"{path.name}:{digest}"
    else:
        seed = source
    if page_range is not None:
        seed = f"{seed}:pages-{page_range[0]}-{page_range[1]}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"mind://doc/{seed}"))


_compute_doc_id = compute_doc_id


class DoclingParser:
    """Parse documents with Docling while preserving headings, tables, pages, and structure."""

    def __init__(self, converter: Any | None = None, do_ocr: bool = True) -> None:
        self._converter = converter
        self.do_ocr = do_ocr

    @property
    def converter(self) -> Any:
        """Lazily initialize Docling's DocumentConverter."""
        if self._converter is None:
            from docling.document_converter import DocumentConverter

            if not self.do_ocr:
                from docling.datamodel.base_models import InputFormat
                from docling.datamodel.pipeline_options import PdfPipelineOptions
                from docling.document_converter import PdfFormatOption

                opts = PdfPipelineOptions(do_ocr=False)
                self._converter = DocumentConverter(
                    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
                )
            else:
                self._converter = DocumentConverter()
        return self._converter

    def parse(
        self,
        source: str | Path,
        page_range: tuple[int, int] | None = None,
    ) -> ParsedDocument:
        """Convert a file path or URL into a structured ParsedDocument."""
        source_path = Path(source) if not str(source).startswith(("http://", "https://")) else None
        if source_path is not None:
            if not source_path.exists():
                raise FileNotFoundError(f"Document not found: {source_path}")
            source_str = str(source_path.resolve())
            filename = source_path.name
            file_type = source_path.suffix.lstrip(".").lower() or "unknown"
        else:
            source_str = str(source)
            filename = source_str.rstrip("/").split("/")[-1] or "remote_document"
            file_type = Path(filename).suffix.lstrip(".").lower() or "url"

        if page_range is not None:
            result = self.converter.convert(source_str, page_range=page_range)
        else:
            result = self.converter.convert(source_str)
        doc = result.document
        return self.extract_from_docling_document(
            doc=doc,
            source=source_str,
            filename=filename,
            file_type=file_type,
            path=source_path,
            page_range=page_range,
        )

    def extract_from_docling_document(
        self,
        doc: Any,
        source: str,
        filename: str,
        file_type: str,
        path: Path | None = None,
        page_range: tuple[int, int] | None = None,
    ) -> ParsedDocument:
        """Extract structured elements, headings, tables, and metadata from a DoclingDocument."""
        elements: list[DocumentElement] = []
        heading_stack: list[tuple[int, str]] = []
        doc_title = ""
        table_count = 0
        heading_count = 0
        seen_pages: set[int] = set()

        for item, tree_level in doc.iterate_items():
            raw_label = getattr(item, "label", "")
            label_str = raw_label.value if hasattr(raw_label, "value") else str(raw_label)
            element_type = _label_to_element_type(label_str)
            page_numbers, bbox = _extract_provenance(item)
            seen_pages.update(page_numbers)

            if element_type == "heading":
                text = str(getattr(item, "text", "") or "").strip()
                if not text:
                    continue
                heading_level = getattr(item, "level", None)
                if not isinstance(heading_level, int):
                    heading_level = 0 if label_str.lower() == "title" else max(1, int(tree_level))

                if not doc_title:
                    doc_title = text

                while heading_stack and heading_stack[-1][0] >= heading_level:
                    heading_stack.pop()
                heading_stack.append((heading_level, text))
                heading_count += 1

                elements.append(
                    DocumentElement(
                        content=text,
                        element_type="heading",
                        headings=[h for _, h in heading_stack],
                        page_numbers=page_numbers,
                        bbox=bbox,
                        extra={"heading_level": heading_level, "docling_label": label_str},
                    )
                )
                continue

            if element_type == "table":
                table_md = _export_table_markdown(item, doc)
                if not table_md:
                    continue
                table_count += 1
                table_data = getattr(item, "data", None)
                extra: dict[str, Any] = {
                    "table_index": table_count,
                    "docling_label": label_str,
                }
                if table_data is not None:
                    num_rows = getattr(table_data, "num_rows", None)
                    num_cols = getattr(table_data, "num_cols", None)
                    if num_rows is not None:
                        extra["num_rows"] = int(num_rows)
                    if num_cols is not None:
                        extra["num_cols"] = int(num_cols)

                elements.append(
                    DocumentElement(
                        content=table_md,
                        element_type="table",
                        headings=[h for _, h in heading_stack],
                        page_numbers=page_numbers,
                        bbox=bbox,
                        extra=extra,
                    )
                )
                continue

            text = str(getattr(item, "text", "") or "").strip()
            if not text:
                continue

            elements.append(
                DocumentElement(
                    content=text,
                    element_type=element_type,
                    headings=[h for _, h in heading_stack],
                    page_numbers=page_numbers,
                    bbox=bbox,
                    extra={"docling_label": label_str},
                )
            )

        doc_pages = getattr(doc, "pages", None)
        if isinstance(doc_pages, dict) and doc_pages:
            page_count = len(doc_pages)
        elif seen_pages:
            page_count = max(seen_pages)
        else:
            page_count = 0

        full_markdown = ""
        export_md = getattr(doc, "export_to_markdown", None)
        if callable(export_md):
            full_markdown = str(export_md())

        metadata = DocumentMetadata(
            doc_id=compute_doc_id(source, path=path, page_range=page_range),
            source=source,
            filename=filename,
            file_type=file_type,
            title=doc_title or Path(filename).stem,
            page_count=page_count,
            table_count=table_count,
            heading_count=heading_count,
        )

        return ParsedDocument(
            metadata=metadata,
            elements=elements,
            full_markdown=full_markdown,
        )
