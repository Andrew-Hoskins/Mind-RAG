"""Atomic JSONL audit logger for Mind RAG queries and citations."""

from __future__ import annotations

import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mind.models import SearchResult


def build_cited_files(sources: list[SearchResult]) -> list[dict[str, Any]]:
    """Convert retrieved SearchResult chunks into structured audit citation records."""
    cited: list[dict[str, Any]] = []
    for src in sources:
        cited.append(
            {
                "filename": src.filename or src.source or "unknown",
                "pages": list(src.page_numbers),
                "section_path": src.section_path,
                "score": round(float(src.score), 4),
            }
        )
    return cited


def extract_cited_filenames(sources: list[SearchResult]) -> list[str]:
    """Return deduplicated cited filenames in retrieval rank order."""
    return list(dict.fromkeys(src.filename for src in sources if src.filename))


class AuditLogger:
    """Thread-safe, atomic-append JSONL audit logger for RAG queries."""

    def __init__(self, path: str | Path = Path("./data/audit_log.jsonl")) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def log_query(
        self,
        *,
        user: str,
        original_query: str,
        rewritten_query: str | None,
        search_mode: str,
        rerank: bool,
        sources: list[SearchResult],
        model: str,
        usage: dict[str, int] | None,
        retrieval_ms: float,
        generation_ms: float,
    ) -> dict[str, Any]:
        """Append a single structured audit record to the JSONL log atomically."""
        raw_usage = usage or {}
        prompt_t = int(raw_usage.get("prompt_tokens", 0) or 0)
        comp_t = int(raw_usage.get("completion_tokens", 0) or 0)
        total_t = int(raw_usage.get("total_tokens", 0) or (prompt_t + comp_t))

        entry: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "user": user or "local",
            "original_query": original_query,
            "rewritten_query": rewritten_query,
            "search_mode": search_mode,
            "rerank": bool(rerank),
            "cited_files": build_cited_files(sources),
            "model": model,
            "usage": {
                "prompt_tokens": prompt_t,
                "completion_tokens": comp_t,
                "total_tokens": total_t,
            },
            "retrieval_ms": round(float(retrieval_ms), 1),
            "generation_ms": round(float(generation_ms), 1),
        }

        payload = (json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8")
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            try:
                os.write(fd, payload)
            finally:
                os.close(fd)

        return entry

    def read_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        """Read up to the most recent `limit` audit records (newest first)."""
        if limit <= 0 or not self.path.is_file():
            return []

        entries: list[dict[str, Any]] = []
        with self._lock:
            try:
                lines = self.path.read_text(encoding="utf-8").splitlines()
            except OSError:
                return []

        for line in reversed(lines):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except ValueError:
                continue
            if isinstance(parsed, dict):
                entries.append(parsed)
                if len(entries) >= limit:
                    break
        return entries
