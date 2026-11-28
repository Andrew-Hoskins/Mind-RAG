"""Tests for DoclingParser metadata, heading hierarchy, table, and page extraction."""

from dataclasses import dataclass, field
from typing import Any

from mind.ingestion.parser import DoclingParser


@dataclass
class _FakeBBox:
    l: float
    t: float
    r: float
    b: float


@dataclass
class _FakeProv:
    page_no: int
    bbox: _FakeBBox | None = None


@dataclass
class _FakeTableData:
    num_rows: int
    num_cols: int


@dataclass
class _FakeItem:
    label: str
    text: str = ""
    level: int | None = None
    prov: list[_FakeProv] = field(default_factory=list)
    data: _FakeTableData | None = None
    table_md: str = ""

    def export_to_markdown(self, doc: Any = None) -> str:
        return self.table_md


class _FakeDoclingDoc:
    def __init__(self, items: list[tuple[_FakeItem, int]], pages: dict[int, Any]) -> None:
        self._items = items
        self.pages = pages

    def iterate_items(self):
        return iter(self._items)

    def export_to_markdown(self) -> str:
        return "# Quarterly Report\n\nRevenue grew 20%."


def test_docling_parser_extracts_structure_headings_tables_and_pages() -> None:
    items = [
        (_FakeItem(label="title", text="Quarterly Report", prov=[_FakeProv(1)]), 0),
        (
            _FakeItem(
                label="section_header",
                text="Financials",
                level=1,
                prov=[_FakeProv(1)],
            ),
            1,
        ),
        (
            _FakeItem(
                label="text",
                text="Revenue increased by 20% year over year.",
                prov=[_FakeProv(1, _FakeBBox(10, 20, 300, 50))],
            ),
            2,
        ),
        (
            _FakeItem(
                label="table",
                prov=[_FakeProv(2)],
                data=_FakeTableData(num_rows=3, num_cols=2),
                table_md="| Quarter | Revenue |\n|---|---|\n| Q1 | $10M |\n| Q2 | $12M |",
            ),
            2,
        ),
    ]
    fake_doc = _FakeDoclingDoc(items=items, pages={1: {}, 2: {}})

    parser = DoclingParser()
    parsed = parser.extract_from_docling_document(
        doc=fake_doc,
        source="/tmp/report.pdf",
        filename="report.pdf",
        file_type="pdf",
    )

    assert parsed.metadata.title == "Quarterly Report"
    assert parsed.metadata.page_count == 2
    assert parsed.metadata.heading_count == 2
    assert parsed.metadata.table_count == 1
    assert parsed.metadata.filename == "report.pdf"

    text_elem = next(e for e in parsed.elements if e.element_type == "text")
    assert text_elem.headings == ["Quarterly Report", "Financials"]
    assert text_elem.page_numbers == [1]
    assert text_elem.bbox == {"l": 10.0, "t": 20.0, "r": 300.0, "b": 50.0}

    table_elem = next(e for e in parsed.elements if e.element_type == "table")
    assert table_elem.headings == ["Quarterly Report", "Financials"]
    assert table_elem.page_numbers == [2]
    assert table_elem.extra["num_rows"] == 3
    assert table_elem.extra["num_cols"] == 2
    assert "| Q2 | $12M |" in table_elem.content
