"""FastAPI server encapsulating all Mind RAG retrieval, generation, evaluation, and audit logging."""

from __future__ import annotations

import inspect
import json
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from mind.api.schemas import (
    ChatMessage,
    ChatStreamRequest,
    EvalRequest,
    FilesResponse,
    FileSummary,
    HealthResponse,
    OpenAIChatCompletionRequest,
)
from mind.audit import AuditLogger, extract_cited_filenames
from mind.config import Settings, get_settings
from mind.eval.runner import evaluate_retrieval, load_eval_cases
from mind.ingestion.parser import SUPPORTED_EXTENSIONS
from mind.models import SearchMode, SearchResult
from mind.pipeline import MindPipeline

logger = logging.getLogger(__name__)

DEFAULT_WEB_DIR = Path(__file__).resolve().parent.parent / "web"
DEFAULT_DATA_DIR = Path("./Data")
DEFAULT_EVAL_CACHE_PATH = Path("./data/last_eval.json")

OPENAI_MODELS: list[dict[str, str]] = [
    {"id": "mind-rag", "object": "model", "owned_by": "mind"},
    {"id": "mind-rag-rerank", "object": "model", "owned_by": "mind"},
    {"id": "mind-rag-sparse", "object": "model", "owned_by": "mind"},
]

MODEL_MODE_MAP: dict[str, tuple[SearchMode, bool]] = {
    "mind-rag": ("hybrid", False),
    "mind-rag-rerank": ("hybrid", True),
    "mind-rag-sparse": ("sparse", False),
}


def _resolve_openai_model(model_id: str) -> tuple[SearchMode, bool]:
    """Map an OpenAI model identifier to (search_mode, rerank)."""
    normalized = (model_id or "mind-rag").strip().lower()
    if normalized in MODEL_MODE_MAP:
        return MODEL_MODE_MAP[normalized]
    return ("hybrid", False)


def _normalize_usage(usage: dict[str, int] | None) -> dict[str, int]:
    """Ensure usage dict always contains integer prompt, completion, and total token counts."""
    raw = usage or {}
    prompt_t = int(raw.get("prompt_tokens", 0) or 0)
    comp_t = int(raw.get("completion_tokens", 0) or 0)
    total_t = int(raw.get("total_tokens", 0) or (prompt_t + comp_t))
    return {
        "prompt_tokens": prompt_t,
        "completion_tokens": comp_t,
        "total_tokens": total_t,
    }


def _extract_query_and_history(
    messages: list[ChatMessage],
) -> tuple[str, list[dict[str, str]]]:
    """Extract the latest user question and preceding user/assistant conversation history."""
    last_user_idx: int | None = None
    for idx in range(len(messages) - 1, -1, -1):
        if messages[idx].role.strip().lower() == "user" and messages[idx].text_content().strip():
            last_user_idx = idx
            break

    if last_user_idx is None:
        raise HTTPException(status_code=400, detail="At least one non-empty user message is required.")

    question = messages[last_user_idx].text_content().strip()
    history: list[dict[str, str]] = []
    for msg in messages[:last_user_idx]:
        role = msg.role.strip().lower()
        content = msg.text_content().strip()
        if role in ("user", "assistant") and content:
            history.append({"role": role, "content": content})

    return question, history


def _maybe_rewrite_query(
    pipeline: MindPipeline,
    question: str,
    history: list[dict[str, str]],
    total_messages: int,
) -> str | None:
    """Rewrite a follow-up question into a standalone query when multi-turn rewriting is enabled."""
    if total_messages <= 1 or not history or not pipeline.settings.enable_query_rewrite:
        return None
    rewrite_fn = getattr(pipeline.llm, "rewrite_query", None)
    if not callable(rewrite_fn):
        return None
    try:
        rewritten = str(rewrite_fn(question=question, history=history)).strip()
    except TypeError:
        rewritten = str(rewrite_fn(question, history)).strip()
    except Exception:
        logger.warning("Query rewriting failed; using original query", exc_info=True)
        return None
    if not rewritten or rewritten.lower() == question.lower():
        return None
    return rewritten


def _accepts_kwarg(fn: Any, kwarg: str) -> bool:
    """Return True if callable `fn` accepts `kwarg` explicitly or via **kwargs."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == kwarg:
            return True
    return False


def _call_llm_generate(
    pipeline: MindPipeline,
    *,
    question: str,
    sources: list[SearchResult],
    history: list[dict[str, str]],
    max_tokens: int | None = None,
) -> tuple[str, str, dict[str, int]]:
    """Invoke pipeline.llm.generate with optional kwargs only when supported by the implementation."""
    gen_fn = pipeline.llm.generate
    kwargs: dict[str, Any] = {
        "question": question,
        "contexts": sources,
    }
    if max_tokens is not None and _accepts_kwarg(gen_fn, "max_tokens"):
        kwargs["max_tokens"] = max_tokens
    if history and _accepts_kwarg(gen_fn, "history"):
        kwargs["history"] = history
    answer, model_used, usage = gen_fn(**kwargs)
    return answer, model_used, _normalize_usage(usage)


def _iter_llm_stream(
    pipeline: MindPipeline,
    *,
    question: str,
    sources: list[SearchResult],
    history: list[dict[str, str]],
    max_tokens: int | None = None,
) -> Iterator[tuple[str, Any]]:
    """Yield ('delta', text) chunks followed by ('final', (model_used, usage))."""
    stream_fn = getattr(pipeline.llm, "generate_stream", None)
    if callable(stream_fn):
        kwargs: dict[str, Any] = {
            "question": question,
            "contexts": sources,
        }
        if max_tokens is not None and _accepts_kwarg(stream_fn, "max_tokens"):
            kwargs["max_tokens"] = max_tokens
        if history and _accepts_kwarg(stream_fn, "history"):
            kwargs["history"] = history

        gen = stream_fn(**kwargs)
        model_used = pipeline.settings.openrouter_model
        usage: dict[str, int] = {}
        try:
            while True:
                delta = next(gen)
                if delta:
                    yield ("delta", str(delta))
        except StopIteration as stop:
            if isinstance(stop.value, tuple) and len(stop.value) == 2:
                raw_model, raw_usage = stop.value
                if raw_model:
                    model_used = str(raw_model)
                if isinstance(raw_usage, dict):
                    usage = raw_usage
        yield ("final", (model_used, _normalize_usage(usage)))
        return

    answer, model_used, usage = _call_llm_generate(
        pipeline,
        question=question,
        sources=sources,
        history=history,
        max_tokens=max_tokens,
    )
    if answer:
        yield ("delta", answer)
    yield ("final", (model_used, usage))


def _format_sources_footer(sources: list[SearchResult]) -> str:
    """Format a compact Markdown Sources footer for OpenAI-compatible chat responses."""
    if not sources:
        return ""
    lines = ["", "", "**Sources:**"]
    for idx, src in enumerate(sources, start=1):
        name = src.filename or src.source or "unknown"
        parts = [f"- [{idx}] `{name}`"]
        if src.page_numbers:
            pages_str = ", ".join(str(p) for p in src.page_numbers)
            parts.append(f"(p. {pages_str})")
        if src.section_path:
            parts.append(f"— {src.section_path}")
        lines.append(" ".join(parts))
    return "\n".join(lines)


def _serialize_source(src: SearchResult) -> dict[str, Any]:
    """Serialize a SearchResult for SSE meta payloads."""
    return {
        "filename": src.filename,
        "section_path": src.section_path,
        "page_numbers": list(src.page_numbers),
        "element_type": src.element_type,
        "score": round(float(src.score), 4),
        "text": src.text,
    }


def _sse_event(event: str, data: dict[str, Any]) -> str:
    """Format a named Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _openai_sse_chunk(
    *,
    completion_id: str,
    created: int,
    model: str,
    delta: dict[str, Any],
    finish_reason: str | None = None,
    usage: dict[str, int] | None = None,
) -> str:
    """Format an OpenAI Chat Completions streaming SSE frame."""
    payload: dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        payload["usage"] = usage
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _load_cached_eval(path: Path) -> dict[str, Any] | None:
    """Load the cached latest eval result from disk if present and valid."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _save_cached_eval(path: Path, data: dict[str, Any]) -> None:
    """Atomically persist the latest eval metrics JSON to disk."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp_path, path)
    except OSError:
        logger.warning("Could not persist eval cache to %s", path, exc_info=True)


def _scan_indexed_files(pipeline: MindPipeline) -> dict[str, dict[str, Any]]:
    """Scroll Qdrant payloads and aggregate chunk, token, page, and section stats by filename."""
    files_map: dict[str, dict[str, Any]] = {}
    client = pipeline.vectorstore.client
    collection = pipeline.vectorstore.collection_name

    offset: Any = None
    while True:
        points, next_offset = client.scroll(
            collection_name=collection,
            limit=500,
            offset=offset,
            with_payload=[
                "filename",
                "token_count",
                "page_numbers",
                "headings",
                "section_path",
                "chunk_index",
            ],
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            filename = str(payload.get("filename") or "").strip()
            if not filename:
                continue

            bucket = files_map.setdefault(
                filename,
                {
                    "filename": filename,
                    "chunks": 0,
                    "tokens": 0,
                    "pages_set": set(),
                    "sections_order": {},
                    "indexed": True,
                    "in_data_dir": False,
                },
            )
            bucket["chunks"] += 1
            bucket["tokens"] += int(payload.get("token_count", 0) or 0)
            for page in payload.get("page_numbers") or []:
                try:
                    bucket["pages_set"].add(int(page))
                except (TypeError, ValueError):
                    continue

            top_section = ""
            headings = payload.get("headings") or []
            if isinstance(headings, list) and headings:
                top_section = str(headings[0]).strip()
            else:
                sec_path = str(payload.get("section_path") or "").strip()
                if sec_path:
                    top_section = sec_path.split(" > ")[0].strip()

            if top_section:
                chunk_idx = int(payload.get("chunk_index", 0) or 0)
                prev_idx = bucket["sections_order"].get(top_section)
                if prev_idx is None or chunk_idx < prev_idx:
                    bucket["sections_order"][top_section] = chunk_idx

        if next_offset is None:
            break
        offset = next_offset

    for bucket in files_map.values():
        ordered = sorted(bucket["sections_order"].items(), key=lambda kv: (kv[1], kv[0]))
        bucket["sections_list"] = [sec for sec, _ in ordered]

    return files_map


def _scan_data_dir_filenames(data_dir: Path) -> set[str]:
    """Return supported document filenames currently present in the local Data directory."""
    if not data_dir.is_dir():
        return set()
    found: set[str] = set()
    for path in data_dir.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(data_dir).parts
        if any(part.startswith(".") or part.lower() == "qdrant" for part in rel_parts[:-1]):
            continue
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            found.add(path.name)
    return found


def create_app(
    *,
    pipeline: MindPipeline | None = None,
    settings: Settings | None = None,
    audit_logger: AuditLogger | None = None,
    data_dir: Path | None = None,
    eval_cache_path: Path | None = None,
    web_dir: Path | None = None,
) -> FastAPI:
    """Create and configure the Mind FastAPI application with one shared warm MindPipeline."""
    resolved_web_dir = web_dir or DEFAULT_WEB_DIR
    resolved_data_dir = data_dir or DEFAULT_DATA_DIR
    resolved_eval_cache = eval_cache_path or DEFAULT_EVAL_CACHE_PATH
    boot_settings = settings or (pipeline.settings if pipeline is not None else get_settings())

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        active_settings = boot_settings
        owns_pipeline = pipeline is None
        active_pipeline = pipeline if pipeline is not None else MindPipeline(settings=active_settings)
        active_audit = audit_logger or AuditLogger(active_settings.audit_log_path)

        app_instance.state.settings = active_settings
        app_instance.state.pipeline = active_pipeline
        app_instance.state.audit_logger = active_audit
        app_instance.state.data_dir = resolved_data_dir
        app_instance.state.eval_cache_path = resolved_eval_cache
        app_instance.state.last_eval = _load_cached_eval(resolved_eval_cache)

        try:
            yield
        finally:
            if owns_pipeline:
                close_fn = getattr(active_pipeline.vectorstore.client, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        logger.debug("Error closing Qdrant client on shutdown", exc_info=True)

    app_instance = FastAPI(
        title="Mind RAG API",
        description="Local FastAPI backend for Mind RAG UI and OpenAI-compatible Open WebUI integration.",
        version="0.1.0",
        lifespan=lifespan,
    )

    app_instance.add_middleware(
        CORSMiddleware,
        allow_origins=boot_settings.cors_origins_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "Accept"],
    )

    app_instance.mount(
        "/static",
        StaticFiles(directory=str(resolved_web_dir), check_dir=False),
        name="static",
    )

    def _get_pipeline(request: Request) -> MindPipeline:
        return request.app.state.pipeline  # type: ignore[no-any-return]

    def _get_audit(request: Request) -> AuditLogger:
        return request.app.state.audit_logger  # type: ignore[no-any-return]

    # ------------------------------------------------------------------
    # Mind Web UI
    # ------------------------------------------------------------------

    @app_instance.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_path = resolved_web_dir / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Mind Web UI index.html not found.")
        return FileResponse(index_path, headers={"Cache-Control": "no-cache"})

    # ------------------------------------------------------------------
    # OpenAI-Compatible Endpoints (for Open WebUI)
    # ------------------------------------------------------------------

    @app_instance.get("/v1/models")
    def list_openai_models() -> dict[str, Any]:
        return {"object": "list", "data": OPENAI_MODELS}

    @app_instance.post("/v1/chat/completions", response_model=None)
    def openai_chat_completions(
        body: OpenAIChatCompletionRequest,
        request: Request,
    ) -> JSONResponse | StreamingResponse:
        active_pipeline = _get_pipeline(request)
        active_audit = _get_audit(request)

        original_query, history = _extract_query_and_history(body.messages)
        search_mode, rerank = _resolve_openai_model(body.model)
        user_id = (body.user or "open-webui").strip() or "open-webui"
        filters = {"filename": body.filename} if body.filename else None
        top_k = body.top_k or active_pipeline.settings.top_k

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created_ts = int(time.time())

        if not body.stream:
            rewritten_query = _maybe_rewrite_query(
                active_pipeline, original_query, history, len(body.messages)
            )
            retrieval_query = rewritten_query or original_query

            t_ret = time.perf_counter()
            sources = active_pipeline.retrieve(
                query=retrieval_query,
                top_k=top_k,
                filters=filters,
                search_mode=search_mode,
                rerank=rerank,
            )
            retrieval_ms = (time.perf_counter() - t_ret) * 1000.0

            t_gen = time.perf_counter()
            answer, model_used, usage = _call_llm_generate(
                active_pipeline,
                question=original_query,
                sources=sources,
                history=history,
                max_tokens=body.max_tokens,
            )
            generation_ms = (time.perf_counter() - t_gen) * 1000.0

            full_answer = answer + _format_sources_footer(sources)
            active_pipeline._usage.record(
                usage, retrieval_ms=retrieval_ms, generation_ms=generation_ms
            )
            active_audit.log_query(
                user=user_id,
                original_query=original_query,
                rewritten_query=rewritten_query,
                search_mode=search_mode,
                rerank=rerank,
                sources=sources,
                model=model_used,
                usage=usage,
                retrieval_ms=retrieval_ms,
                generation_ms=generation_ms,
            )

            return JSONResponse(
                content={
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created_ts,
                    "model": body.model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": full_answer},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": usage,
                }
            )

        def event_stream() -> Iterator[str]:
            rewritten_query = _maybe_rewrite_query(
                active_pipeline, original_query, history, len(body.messages)
            )
            retrieval_query = rewritten_query or original_query

            t_ret = time.perf_counter()
            sources = active_pipeline.retrieve(
                query=retrieval_query,
                top_k=top_k,
                filters=filters,
                search_mode=search_mode,
                rerank=rerank,
            )
            retrieval_ms = (time.perf_counter() - t_ret) * 1000.0

            yield _openai_sse_chunk(
                completion_id=completion_id,
                created=created_ts,
                model=body.model,
                delta={"role": "assistant", "content": ""},
            )

            t_gen = time.perf_counter()
            model_used = active_pipeline.settings.openrouter_model
            usage = _normalize_usage(None)

            for kind, payload in _iter_llm_stream(
                active_pipeline,
                question=original_query,
                sources=sources,
                history=history,
                max_tokens=body.max_tokens,
            ):
                if kind == "delta":
                    yield _openai_sse_chunk(
                        completion_id=completion_id,
                        created=created_ts,
                        model=body.model,
                        delta={"content": payload},
                    )
                elif kind == "final":
                    model_used, usage = payload

            generation_ms = (time.perf_counter() - t_gen) * 1000.0

            sources_footer = _format_sources_footer(sources)
            if sources_footer:
                yield _openai_sse_chunk(
                    completion_id=completion_id,
                    created=created_ts,
                    model=body.model,
                    delta={"content": sources_footer},
                )

            active_pipeline._usage.record(
                usage, retrieval_ms=retrieval_ms, generation_ms=generation_ms
            )
            active_audit.log_query(
                user=user_id,
                original_query=original_query,
                rewritten_query=rewritten_query,
                search_mode=search_mode,
                rerank=rerank,
                sources=sources,
                model=model_used,
                usage=usage,
                retrieval_ms=retrieval_ms,
                generation_ms=generation_ms,
            )

            yield _openai_sse_chunk(
                completion_id=completion_id,
                created=created_ts,
                model=body.model,
                delta={},
                finish_reason="stop",
                usage=usage,
            )
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # ------------------------------------------------------------------
    # Mind UI Endpoints
    # ------------------------------------------------------------------

    @app_instance.get("/api/health", response_model=HealthResponse)
    def api_health(request: Request) -> HealthResponse:
        active_pipeline = _get_pipeline(request)
        collection = active_pipeline.vectorstore.collection_name
        client = getattr(active_pipeline.vectorstore, "client", None)
        if client is not None and hasattr(client, "get_collection"):
            info = client.get_collection(collection)
            points_count = int(info.points_count or 0)
        else:
            stats = active_pipeline.vectorstore.stats()
            points_count = int(stats.get("points_count", 0) or 0)
        return HealthResponse(status="ok", collection=collection, points_count=points_count)

    @app_instance.get("/api/files", response_model=FilesResponse)
    def api_files(request: Request) -> FilesResponse:
        active_pipeline = _get_pipeline(request)
        active_data_dir: Path = request.app.state.data_dir

        indexed_map = _scan_indexed_files(active_pipeline)
        data_dir_files = _scan_data_dir_filenames(active_data_dir)

        for fname in data_dir_files:
            if fname in indexed_map:
                indexed_map[fname]["in_data_dir"] = True
            else:
                indexed_map[fname] = {
                    "filename": fname,
                    "chunks": 0,
                    "tokens": 0,
                    "pages_set": set(),
                    "sections_list": [],
                    "indexed": False,
                    "in_data_dir": True,
                }

        summaries = [
            FileSummary(
                filename=item["filename"],
                chunks=int(item["chunks"]),
                tokens=int(item["tokens"]),
                pages=sorted(item["pages_set"]),
                sections=list(item["sections_list"]),
                indexed=bool(item["indexed"]),
                in_data_dir=bool(item["in_data_dir"]),
            )
            for item in indexed_map.values()
        ]
        summaries.sort(key=lambda f: (not f.indexed, f.filename.lower()))
        return FilesResponse(files=summaries, total_files=len(summaries))

    @app_instance.get("/api/stats")
    def api_stats(request: Request) -> dict[str, Any]:
        active_pipeline = _get_pipeline(request)
        active_audit = _get_audit(request)
        stats_data = active_pipeline.stats()
        stats_data["eval_metrics"] = request.app.state.last_eval
        stats_data["recent_audit"] = active_audit.read_recent(limit=10)
        return stats_data

    @app_instance.post("/api/eval")
    def api_eval(
        request: Request,
        body: Annotated[EvalRequest | None, Body()] = None,
    ) -> dict[str, Any]:
        req = body or EvalRequest()
        active_pipeline = _get_pipeline(request)
        cache_path: Path = request.app.state.eval_cache_path

        try:
            cases = load_eval_cases(req.dataset)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        report = evaluate_retrieval(
            active_pipeline,
            cases,
            top_k=req.top_k,
            search_mode=req.mode,
            rerank=req.rerank,
        )

        result: dict[str, Any] = {
            "dataset": req.dataset,
            "config": report.label,
            "top_k": report.top_k,
            "total_cases": report.total_cases,
            "hit_at_k": round(report.hit_at_k, 4),
            "mrr_at_k": round(report.mrr_at_k, 4),
            "avg_keyword_recall": round(report.avg_keyword_recall, 4),
            "avg_latency_ms": round(report.avg_latency_ms, 2),
            "cases": [
                {
                    "case_id": c.case_id,
                    "question": c.question,
                    "hit": c.hit,
                    "reciprocal_rank": round(c.reciprocal_rank, 4),
                    "keyword_recall": round(c.keyword_recall, 4),
                    "latency_ms": round(c.latency_ms, 2),
                    "top_pages": c.top_pages,
                    "matched_rank": c.matched_rank,
                }
                for c in report.case_results
            ],
        }

        request.app.state.last_eval = result
        _save_cached_eval(cache_path, result)
        return result

    @app_instance.post("/api/chat/stream")
    def api_chat_stream(body: ChatStreamRequest, request: Request) -> StreamingResponse:
        active_pipeline = _get_pipeline(request)
        active_audit = _get_audit(request)

        original_query, history = _extract_query_and_history(body.messages)
        filters = {"filename": body.filename} if body.filename else None
        user_id = (body.user or "local").strip() or "local"

        def event_stream() -> Iterator[str]:
            try:
                rewritten_query = _maybe_rewrite_query(
                    active_pipeline, original_query, history, len(body.messages)
                )
                retrieval_query = rewritten_query or original_query

                t_ret = time.perf_counter()
                sources = active_pipeline.retrieve(
                    query=retrieval_query,
                    top_k=body.top_k,
                    filters=filters,
                    search_mode=body.search_mode,
                    rerank=body.rerank,
                )
                retrieval_ms = (time.perf_counter() - t_ret) * 1000.0

                yield _sse_event(
                    "meta",
                    {
                        "rewritten_query": rewritten_query,
                        "sources": [_serialize_source(src) for src in sources],
                        "retrieval_ms": round(retrieval_ms, 1),
                        "search_mode": body.search_mode,
                        "rerank": body.rerank,
                    },
                )

                t_gen = time.perf_counter()
                answer_parts: list[str] = []
                model_used = active_pipeline.settings.openrouter_model
                usage = _normalize_usage(None)

                for kind, payload in _iter_llm_stream(
                    active_pipeline,
                    question=original_query,
                    sources=sources,
                    history=history,
                ):
                    if kind == "delta":
                        answer_parts.append(payload)
                        yield _sse_event("token", {"delta": payload})
                    elif kind == "final":
                        model_used, usage = payload

                generation_ms = (time.perf_counter() - t_gen) * 1000.0
                full_answer = "".join(answer_parts)
                cited_files = extract_cited_filenames(sources)

                active_pipeline._usage.record(
                    usage, retrieval_ms=retrieval_ms, generation_ms=generation_ms
                )
                active_audit.log_query(
                    user=user_id,
                    original_query=original_query,
                    rewritten_query=rewritten_query,
                    search_mode=body.search_mode,
                    rerank=body.rerank,
                    sources=sources,
                    model=model_used,
                    usage=usage,
                    retrieval_ms=retrieval_ms,
                    generation_ms=generation_ms,
                )

                yield _sse_event(
                    "done",
                    {
                        "answer": full_answer,
                        "model": model_used,
                        "usage": usage,
                        "retrieval_ms": round(retrieval_ms, 1),
                        "generation_ms": round(generation_ms, 1),
                        "cited_files": cited_files,
                    },
                )
            except Exception as exc:
                logger.exception("Error while streaming chat response")
                yield _sse_event("error", {"message": str(exc)})

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app_instance


app = create_app()
