"""Typer + Rich CLI for Mind RAG pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from mind.eval.runner import evaluate_retrieval, load_eval_cases
from mind.ingestion.parser import DoclingParser
from mind.models import SearchMode
from mind.pipeline import MindPipeline

app = typer.Typer(
    name="mind",
    help="Mind — RAG pipeline powered by Docling, BGE-M3, BM25, Qdrant Hybrid RRF, and OpenRouter.",
    no_args_is_help=True,
)
console = Console()


# ----------------------------------------------------------------------
# CLI Helpers
# ----------------------------------------------------------------------


def _parse_page_range(pages: str | None) -> tuple[int, int] | None:
    """Parse a 1-based page range string like '1-100' into (start, end)."""
    if not pages:
        return None
    parts = pages.split("-", maxsplit=1)
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise typer.BadParameter("Use START-END format, e.g. --pages 1-100.")
    start, end = int(parts[0]), int(parts[1])
    if start < 1 or end < start:
        raise typer.BadParameter("Page range must be 1-based with START <= END.")
    return (start, end)


def _validate_search_mode(mode: str | None) -> SearchMode | None:
    """Validate and normalize the optional CLI --mode flag."""
    if mode is None:
        return None
    normalized = mode.lower()
    if normalized not in ("hybrid", "dense", "sparse"):
        raise typer.BadParameter("Search mode must be one of: hybrid, dense, sparse.")
    return normalized  # type: ignore[return-value]


def _resolve_mode_label(
    pipeline: MindPipeline,
    search_mode: SearchMode | None,
    rerank: bool | None,
) -> str:
    """Build a human-readable retrieval label such as 'hybrid' or 'hybrid+rerank'."""
    active_mode = search_mode or pipeline.settings.search_mode
    use_rerank = pipeline.settings.enable_reranker if rerank is None else rerank
    return f"{active_mode}+rerank" if use_rerank else active_mode


def _format_duration_ms(ms: float) -> str:
    """Format milliseconds cleanly as '110ms' or '1.42s'."""
    return f"{ms / 1000:.2f}s" if ms >= 1000 else f"{ms:.0f}ms"


# ----------------------------------------------------------------------
# Ingestion
# ----------------------------------------------------------------------


@app.command()
def ingest(
    path: Annotated[Path, typer.Argument(exists=True, help="File or directory to ingest.")],
    recursive: Annotated[bool, typer.Option(help="Recursively scan directories.")] = True,
    pages: Annotated[
        str | None,
        typer.Option("--pages", help="Optional 1-based PDF page range, e.g. 1-100."),
    ] = None,
    ocr: Annotated[
        bool,
        typer.Option("--ocr/--no-ocr", help="Enable or disable Docling PDF OCR."),
    ] = True,
    force: Annotated[
        bool,
        typer.Option("-f", "--force", help="Re-ingest even if unchanged document is already indexed."),
    ] = False,
) -> None:
    """Parse documents with Docling, chunk (500 tokens / 15% overlap), embed with BGE-M3 + BM25, and index in Qdrant."""
    page_range = _parse_page_range(pages)
    pipeline = MindPipeline(parser=DoclingParser(do_ocr=ocr))
    with console.status(f"[bold cyan]Ingesting {path}...[/bold cyan]"):
        summaries = (
            pipeline.ingest_directory(path, recursive=recursive, skip_existing=not force)
            if path.is_dir()
            else [pipeline.ingest_file(path, page_range=page_range, skip_existing=not force)]
        )

    if not summaries:
        console.print("[yellow]No supported documents found.[/yellow]")
        return

    table = Table(title="Ingestion Summary")
    table.add_column("File", style="cyan")
    table.add_column("Status")
    table.add_column("Pages", justify="right")
    table.add_column("Headings", justify="right")
    table.add_column("Tables", justify="right")
    table.add_column("Chunks", justify="right", style="green")

    for s in summaries:
        status = str(s.get("status", "indexed"))
        if status == "skipped":
            status_cell = "[yellow]skipped (unchanged)[/yellow]"
        elif status.startswith("error"):
            status_cell = f"[red]{status}[/red]"
        else:
            status_cell = f"[green]{status}[/green]"
        table.add_row(
            str(s["filename"]),
            status_cell,
            str(s["pages"]),
            str(s["headings"]),
            str(s["tables"]),
            str(s["chunks"]),
        )
    console.print(table)


# ----------------------------------------------------------------------
# Search & RAG Generation
# ----------------------------------------------------------------------


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="Search query.")],
    top_k: Annotated[int, typer.Option("-k", "--top-k", help="Number of chunks to retrieve.")] = 5,
    mode: Annotated[
        str | None,
        typer.Option("--mode", "-M", help="Search mode: hybrid, dense, or sparse."),
    ] = None,
    rerank: Annotated[
        bool | None,
        typer.Option("--rerank/--no-rerank", help="Enable or disable cross-encoder reranking."),
    ] = None,
    filename: Annotated[
        str | None, typer.Option("--file", help="Filter by exact filename.")
    ] = None,
    element_type: Annotated[
        str | None, typer.Option("--type", help="Filter by element type (e.g. text, table).")
    ] = None,
) -> None:
    """Search indexed chunks in Qdrant without calling an LLM."""
    search_mode = _validate_search_mode(mode)
    pipeline = MindPipeline()
    filters = {}
    if filename:
        filters["filename"] = filename
    if element_type:
        filters["element_type"] = element_type

    mode_label = _resolve_mode_label(pipeline, search_mode, rerank)
    with console.status(f"[bold cyan]Searching Qdrant ({mode_label})...[/bold cyan]"):
        results = pipeline.retrieve(
            query,
            top_k=top_k,
            filters=filters or None,
            search_mode=search_mode,
            rerank=rerank,
        )

    if not results:
        console.print("[yellow]No matching chunks found.[/yellow]")
        return

    for idx, res in enumerate(results, start=1):
        pages = ", ".join(str(p) for p in res.page_numbers) or "n/a"
        header = (
            f"[{idx}] {res.filename} | score={res.score:.3f} | "
            f"type={res.element_type} | pages={pages}"
        )
        if res.section_path:
            header += f" | section={res.section_path}"
        console.print(Panel(res.text, title=header, border_style="blue"))


@app.command()
def query(
    question: Annotated[str, typer.Argument(help="Question to ask your indexed documents.")],
    top_k: Annotated[
        int, typer.Option("-k", "--top-k", help="Number of context chunks to retrieve.")
    ] = 5,
    mode: Annotated[
        str | None,
        typer.Option("--mode", "-M", help="Search mode: hybrid, dense, or sparse."),
    ] = None,
    rerank: Annotated[
        bool | None,
        typer.Option("--rerank/--no-rerank", help="Enable or disable cross-encoder reranking."),
    ] = None,
    model: Annotated[
        str | None, typer.Option("-m", "--model", help="Override OpenRouter model.")
    ] = None,
    max_tokens: Annotated[
        int | None,
        typer.Option("--max-tokens", help="Override max output tokens for this query."),
    ] = None,
    filename: Annotated[
        str | None, typer.Option("--file", help="Filter by exact filename.")
    ] = None,
) -> None:
    """Ask a question using Qdrant retrieval and OpenRouter generation."""
    search_mode = _validate_search_mode(mode)
    pipeline = MindPipeline()
    filters = {"filename": filename} if filename else None
    mode_label = _resolve_mode_label(pipeline, search_mode, rerank)

    with console.status(
        f"[bold cyan]Retrieving context ({mode_label}) & querying OpenRouter...[/bold cyan]"
    ):
        response = pipeline.query(
            question=question,
            top_k=top_k,
            filters=filters,
            model=model,
            search_mode=search_mode,
            max_tokens=max_tokens,
            rerank=rerank,
        )

    footer_parts: list[str] = []
    if response.usage:
        prompt_t = response.usage.get("prompt_tokens", 0)
        comp_t = response.usage.get("completion_tokens", 0)
        total_t = response.usage.get("total_tokens", prompt_t + comp_t)
        footer_parts.append(
            f"Tokens: {prompt_t:,} prompt + {comp_t:,} completion = {total_t:,} total"
        )
    footer_parts.append(
        f"Retrieve: {_format_duration_ms(response.retrieval_ms)} | "
        f"Generate: {_format_duration_ms(response.generation_ms)}"
    )
    usage_subtitle = " | ".join(footer_parts)

    console.print(
        Panel(
            Markdown(response.answer),
            title=f"Mind Answer ({response.model})",
            subtitle=usage_subtitle,
            border_style="green",
        )
    )

    if response.sources:
        table = Table(title="Retrieved Sources")
        table.add_column("#", justify="right")
        table.add_column("File", style="cyan")
        table.add_column("Section")
        table.add_column("Pages")
        table.add_column("Type")
        table.add_column("Score", justify="right")
        for idx, src in enumerate(response.sources, start=1):
            table.add_row(
                str(idx),
                src.filename,
                src.section_path or "—",
                ", ".join(str(p) for p in src.page_numbers) or "—",
                src.element_type,
                f"{src.score:.3f}",
            )
        console.print(table)


# ----------------------------------------------------------------------
# Inspection, Evaluation & Maintenance
# ----------------------------------------------------------------------


@app.command()
def chunk(
    index: Annotated[
        int | None,
        typer.Argument(help="Optional chunk index to inspect (e.g. 0, 50). Omit to list chunks."),
    ] = None,
    limit: Annotated[
        int, typer.Option("-n", "--limit", help="Maximum number of chunks to display.")
    ] = 3,
    filename: Annotated[
        str | None, typer.Option("--file", help="Filter by exact filename.")
    ] = None,
    element_type: Annotated[
        str | None, typer.Option("--type", help="Filter by element type (e.g. text, table).")
    ] = None,
    vectors: Annotated[
        bool, typer.Option("--vectors", help="Also show dense/BM25 vector summary.")
    ] = False,
) -> None:
    """Inspect stored chunks, metadata payloads, and optional vector summaries in Qdrant."""
    pipeline = MindPipeline()
    effective_limit = 1 if index is not None and limit == 3 else limit
    items = pipeline.vectorstore.get_chunks(
        chunk_index=index,
        filename=filename,
        element_type=element_type,
        limit=effective_limit,
        with_vectors=vectors,
    )

    if not items:
        console.print("[yellow]No matching chunks found.[/yellow]")
        return

    for item in items:
        p = item["payload"]
        meta = Table(show_header=False, box=None, padding=(0, 1))
        meta.add_column("Field", style="cyan")
        meta.add_column("Value", style="green")
        meta.add_row("chunk_id", str(p.get("chunk_id", item["id"])))
        meta.add_row("file", str(p.get("filename", "—")))
        meta.add_row(
            "chunk_index",
            f"{p.get('chunk_index', 0)} / {p.get('total_chunks', '?')}",
        )
        meta.add_row("token_count", str(p.get("token_count", 0)))
        meta.add_row("element_type", str(p.get("element_type", "text")))
        meta.add_row("section_path", str(p.get("section_path") or "—"))
        pages = ", ".join(str(x) for x in p.get("page_numbers", [])) or "—"
        meta.add_row("page_numbers", pages)
        if p.get("extra"):
            meta.add_row("extra", str(p["extra"]))
        if vectors:
            if "dense_dim" in item:
                meta.add_row(
                    "dense_vector",
                    f"{item['dense_dim']}-dim (first 5: {item['dense_preview']})",
                )
            if "bm25_terms" in item:
                meta.add_row("bm25_sparse", f"{item['bm25_terms']} unique weighted terms")

        title = (
            f"Chunk #{p.get('chunk_index', 0)} | {p.get('filename', '')} | "
            f"{p.get('token_count', 0)} tokens | {p.get('element_type', 'text')}"
        )
        console.print(Panel(meta, title=f"{title} — Metadata", border_style="cyan"))
        console.print(Panel(str(p.get("text", "")), title=f"{title} — Text", border_style="blue"))


@app.command(name="eval")
def eval_cmd(
    dataset: Annotated[
        Path,
        typer.Argument(exists=True, help="Path to golden eval JSON dataset."),
    ] = Path("evals/nutrition_eval.json"),
    top_k: Annotated[int, typer.Option("-k", "--top-k", help="Top-K cutoff for Hit@K / MRR@K.")] = 5,
    mode: Annotated[
        str | None,
        typer.Option("--mode", "-M", help="Single search mode to evaluate (hybrid, dense, sparse)."),
    ] = None,
    rerank: Annotated[
        bool,
        typer.Option("--rerank/--no-rerank", help="Enable cross-encoder reranking in single-mode eval."),
    ] = False,
    compare: Annotated[
        bool,
        typer.Option(
            "--compare",
            help="Compare sparse, dense, hybrid, and hybrid+rerank side by side.",
        ),
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option("-v", "--verbose", help="Show per-question breakdown."),
    ] = False,
) -> None:
    """Measure retrieval quality (Hit@K, MRR@K, Keyword Recall, Latency) against a golden dataset."""
    cases = load_eval_cases(dataset)
    pipeline = MindPipeline()

    configs: list[tuple[SearchMode, bool]]
    if compare:
        configs = [
            ("sparse", False),
            ("dense", False),
            ("hybrid", False),
            ("hybrid", True),
        ]
    else:
        selected_mode = _validate_search_mode(mode) or pipeline.settings.search_mode
        configs = [(selected_mode, rerank)]

    reports = []
    for cfg_mode, cfg_rerank in configs:
        label = f"{cfg_mode}+rerank" if cfg_rerank else cfg_mode
        with console.status(f"[bold cyan]Evaluating {label} ({len(cases)} cases)...[/bold cyan]"):
            reports.append(
                evaluate_retrieval(
                    pipeline,
                    cases,
                    top_k=top_k,
                    search_mode=cfg_mode,
                    rerank=cfg_rerank,
                    label=label,
                )
            )

    summary = Table(title=f"Retrieval Evaluation ({dataset.name}, K={top_k}, N={len(cases)})")
    summary.add_column("Config", style="cyan")
    summary.add_column(f"Hit@{top_k}", justify="right", style="green")
    summary.add_column(f"MRR@{top_k}", justify="right", style="green")
    summary.add_column("Keyword Recall", justify="right")
    summary.add_column("Avg Latency", justify="right")

    for rep in reports:
        summary.add_row(
            rep.label,
            f"{rep.hit_at_k * 100:.1f}%",
            f"{rep.mrr_at_k:.3f}",
            f"{rep.avg_keyword_recall * 100:.1f}%",
            f"{rep.avg_latency_ms:.1f} ms",
        )
    console.print(summary)

    if verbose:
        for rep in reports:
            detail = Table(title=f"Per-Question Breakdown — {rep.label}")
            detail.add_column("ID", style="cyan")
            detail.add_column("Hit", justify="center")
            detail.add_column("Rank", justify="right")
            detail.add_column("KW Recall", justify="right")
            detail.add_column("Top Pages")
            detail.add_column("Latency", justify="right")
            for c in rep.case_results:
                detail.add_row(
                    c.case_id,
                    "[green]YES[/green]" if c.hit else "[red]NO[/red]",
                    str(c.matched_rank or "—"),
                    f"{c.keyword_recall * 100:.0f}%",
                    ", ".join(str(p) for p in dict.fromkeys(c.top_pages)) or "—",
                    f"{c.latency_ms:.0f} ms",
                )
            console.print(detail)


@app.command()
def stats() -> None:
    """Display Qdrant collection and Mind pipeline configuration."""
    pipeline = MindPipeline()
    info = pipeline.stats()
    table = Table(title="Mind Pipeline Status")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")
    for k, v in info.items():
        table.add_row(str(k), str(v))
    console.print(table)


@app.command()
def reset(
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt."),
) -> None:
    """Delete all vectors in the Qdrant collection and recreate it."""
    if not yes:
        typer.confirm("Are you sure you want to wipe the Qdrant collection?", abort=True)
    pipeline = MindPipeline()
    pipeline.reset()
    console.print("[green]Qdrant collection reset successfully.[/green]")


@app.command()
def serve(
    host: Annotated[
        str | None,
        typer.Option("--host", help="Host interface to bind (defaults to API_HOST setting)."),
    ] = None,
    port: Annotated[
        int | None,
        typer.Option("--port", help="Port to listen on (defaults to API_PORT setting)."),
    ] = None,
    reload: Annotated[
        bool,
        typer.Option("--reload", help="Enable auto-reload for local development."),
    ] = False,
) -> None:
    """Launch the Mind FastAPI server (Web UI + OpenAI-compatible /v1 endpoints)."""
    import uvicorn

    from mind.config import get_settings

    settings = get_settings()
    bind_host = host or settings.api_host
    bind_port = port or settings.api_port
    console.print(
        f"[bold cyan]Starting Mind API server on http://{bind_host}:{bind_port}[/bold cyan]"
    )
    uvicorn.run(
        "mind.api.app:app",
        host=bind_host,
        port=bind_port,
        reload=reload,
    )


if __name__ == "__main__":
    app()
