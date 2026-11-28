"""Retrieval evaluation runner computing Hit@K, MRR@K, Keyword Recall@K, and latency."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from mind.models import SearchMode, SearchResult

if TYPE_CHECKING:
    from mind.pipeline import MindPipeline


class EvalCase(BaseModel):
    """A single golden retrieval test case."""

    id: str
    question: str
    expected_pages: list[int] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)
    expected_file: str | None = None


@dataclass
class EvalCaseResult:
    """Per-question evaluation metrics."""

    case_id: str
    question: str
    hit: bool
    reciprocal_rank: float
    keyword_recall: float
    latency_ms: float
    top_pages: list[int] = field(default_factory=list)
    matched_rank: int | None = None


@dataclass
class EvalReport:
    """Aggregated retrieval metrics for a single configuration (mode + rerank)."""

    label: str
    search_mode: SearchMode
    rerank: bool
    top_k: int
    total_cases: int
    hit_at_k: float
    mrr_at_k: float
    avg_keyword_recall: float
    avg_latency_ms: float
    case_results: list[EvalCaseResult] = field(default_factory=list)


def load_eval_cases(path: str | Path) -> list[EvalCase]:
    """Load golden eval cases from a JSON file."""
    eval_path = Path(path)
    if not eval_path.is_file():
        raise FileNotFoundError(f"Eval dataset not found: {eval_path}")
    raw = json.loads(eval_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise TypeError("Eval dataset JSON must be a list of case objects.")
    return [EvalCase.model_validate(item) for item in raw]


def _is_relevant_hit(case: EvalCase, result: SearchResult) -> bool:
    """Determine whether a single retrieved chunk satisfies the golden case."""
    if case.expected_file and result.filename != case.expected_file:
        return False

    page_match = bool(
        case.expected_pages and set(case.expected_pages).intersection(result.page_numbers)
    )
    if case.expected_pages:
        return page_match

    if case.expected_keywords:
        haystack = f"{result.section_path} {result.text}".lower()
        return any(kw.lower() in haystack for kw in case.expected_keywords)

    return True


def _keyword_recall(case: EvalCase, results: list[SearchResult]) -> float:
    """Compute fraction of expected_keywords found anywhere in the top-K chunks."""
    if not case.expected_keywords:
        return 1.0 if results else 0.0
    combined = " ".join(f"{r.section_path} {r.text}" for r in results).lower()
    matched = sum(1 for kw in case.expected_keywords if kw.lower() in combined)
    return matched / len(case.expected_keywords)


def evaluate_retrieval(
    pipeline: MindPipeline,
    cases: list[EvalCase],
    *,
    top_k: int = 5,
    search_mode: SearchMode = "hybrid",
    rerank: bool = False,
    label: str | None = None,
) -> EvalReport:
    """Run all eval cases against a pipeline configuration and aggregate metrics."""
    case_results: list[EvalCaseResult] = []

    for case in cases:
        t0 = time.perf_counter()
        results = pipeline.retrieve(
            query=case.question,
            top_k=top_k,
            search_mode=search_mode,
            rerank=rerank,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        matched_rank: int | None = None
        for idx, res in enumerate(results, start=1):
            if _is_relevant_hit(case, res):
                matched_rank = idx
                break

        hit = matched_rank is not None
        rr = (1.0 / matched_rank) if matched_rank is not None else 0.0
        kw_recall = _keyword_recall(case, results)
        top_pages = [p for r in results[:3] for p in r.page_numbers]

        case_results.append(
            EvalCaseResult(
                case_id=case.id,
                question=case.question,
                hit=hit,
                reciprocal_rank=rr,
                keyword_recall=kw_recall,
                latency_ms=latency_ms,
                top_pages=top_pages,
                matched_rank=matched_rank,
            )
        )

    n = len(case_results)
    report_label = label or (f"{search_mode}+rerank" if rerank else search_mode)
    return EvalReport(
        label=report_label,
        search_mode=search_mode,
        rerank=rerank,
        top_k=top_k,
        total_cases=n,
        hit_at_k=sum(1 for c in case_results if c.hit) / n if n else 0.0,
        mrr_at_k=sum(c.reciprocal_rank for c in case_results) / n if n else 0.0,
        avg_keyword_recall=sum(c.keyword_recall for c in case_results) / n if n else 0.0,
        avg_latency_ms=sum(c.latency_ms for c in case_results) / n if n else 0.0,
        case_results=case_results,
    )
