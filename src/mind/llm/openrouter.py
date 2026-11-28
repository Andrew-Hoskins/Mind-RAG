"""OpenRouter LLM client using the OpenAI-compatible Chat Completions API."""

from __future__ import annotations

import logging
from collections.abc import Generator
from typing import Protocol

from openai import OpenAI

from mind.models import SearchResult

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = """You are Mind, a precise research assistant answering questions strictly from the provided document context.

Guidelines:
- Ground your answer in the retrieved context blocks below.
- Cite sources inline using their bracketed numbers, e.g. [1], [2].
- When referencing tables or structured data, preserve exact figures and units.
- If the provided context does not contain enough information to answer the question, state clearly what is missing rather than guessing.
"""

QUERY_REWRITE_SYSTEM_PROMPT = """You rewrite follow-up questions into standalone document search queries.

Rules:
- Use the conversation history to resolve pronouns and implicit references in the latest question.
- Preserve specific domain terms, measurements, names, and numbers.
- If the latest question is already completely standalone, return it unchanged.
- Output ONLY the rewritten search query text with no quotes, labels, or commentary."""

_MAX_HISTORY_MESSAGES = 6
_MAX_HISTORY_CHARS = 1200


class LLMClient(Protocol):
    """Protocol for LLM generation clients."""

    def generate(
        self,
        question: str,
        contexts: list[SearchResult],
        model: str | None = None,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
    ) -> tuple[str, str, dict[str, int]]: ...


def format_context_blocks(contexts: list[SearchResult]) -> str:
    """Format retrieved chunks with filename, section path, pages, and type metadata."""
    if not contexts:
        return "No relevant context was retrieved."

    blocks: list[str] = []
    for idx, item in enumerate(contexts, start=1):
        meta_parts = [f"File: {item.filename or item.source or 'unknown'}"]
        if item.section_path:
            meta_parts.append(f"Section: {item.section_path}")
        if item.page_numbers:
            pages = ", ".join(str(p) for p in item.page_numbers)
            meta_parts.append(f"Pages: {pages}")
        if item.element_type and item.element_type != "text":
            meta_parts.append(f"Type: {item.element_type}")
        meta_parts.append(f"Score: {item.score:.3f}")

        header = f"[{idx}] " + " | ".join(meta_parts)
        blocks.append(f"{header}\n{item.text}")

    return "\n\n---\n\n".join(blocks)


def _trim_history(history: list[dict[str, str]] | None) -> list[dict[str, str]]:
    """Keep recent user/assistant turns within bounded length for prompt assembly."""
    if not history:
        return []
    cleaned: list[dict[str, str]] = []
    for msg in history:
        role = str(msg.get("role", "")).strip().lower()
        content = str(msg.get("content", "")).strip()
        if role in ("user", "assistant") and content:
            if len(content) > _MAX_HISTORY_CHARS:
                content = content[:_MAX_HISTORY_CHARS] + "..."
            cleaned.append({"role": role, "content": content})
    return cleaned[-_MAX_HISTORY_MESSAGES:]


def _build_rag_messages(
    question: str,
    contexts: list[SearchResult],
    system_prompt: str | None = None,
    history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Build chat completion messages combining system prompt, optional history, and context."""
    context_block = format_context_blocks(contexts)
    user_message = (
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n\n"
        "Answer clearly and cite your sources using [1], [2], etc."
    )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt or DEFAULT_SYSTEM_PROMPT},
    ]
    messages.extend(_trim_history(history))
    messages.append({"role": "user", "content": user_message})
    return messages


def _extract_usage(raw_usage: object | None) -> dict[str, int]:
    """Normalize OpenAI/OpenRouter usage objects into a standard token count dict."""
    if raw_usage is None:
        return {}
    prompt_tokens = int(getattr(raw_usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(raw_usage, "completion_tokens", 0) or 0)
    total_tokens = int(getattr(raw_usage, "total_tokens", 0) or (prompt_tokens + completion_tokens))
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


class OpenRouterClient:
    """OpenRouter chat completion client."""

    def __init__(
        self,
        api_key: str,
        model: str = "openai/gpt-4o-mini",
        base_url: str = "https://openrouter.ai/api/v1",
        site_url: str = "http://localhost",
        app_name: str = "Mind RAG Pipeline",
        temperature: float = 0.2,
        max_tokens: int = 4096,
        timeout: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.site_url = site_url
        self.app_name = app_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self._client: OpenAI | None = None

    @property
    def client(self) -> OpenAI:
        """Lazily initialize the OpenAI client pointed at OpenRouter."""
        if not self.api_key:
            raise ValueError(
                "OPENROUTER_API_KEY is not set. Add it to your .env file or environment variables."
            )
        if self._client is None:
            headers: dict[str, str] = {}
            if self.site_url:
                headers["HTTP-Referer"] = self.site_url
            if self.app_name:
                headers["X-Title"] = self.app_name
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                default_headers=headers or None,
                timeout=self.timeout,
                max_retries=self.max_retries,
            )
        return self._client

    def generate(
        self,
        question: str,
        contexts: list[SearchResult],
        model: str | None = None,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> tuple[str, str, dict[str, int]]:
        """Generate a grounded answer via OpenRouter and return (answer, model_used, usage)."""
        selected_model = model or self.model
        messages = _build_rag_messages(
            question=question,
            contexts=contexts,
            system_prompt=system_prompt,
            history=history,
        )

        response = self.client.chat.completions.create(
            model=selected_model,
            temperature=self.temperature,
            max_tokens=max_tokens if max_tokens is not None else self.max_tokens,
            messages=messages,  # type: ignore[arg-type]
        )

        answer = (response.choices[0].message.content or "").strip()
        usage = _extract_usage(response.usage)
        return answer, response.model or selected_model, usage

    def generate_stream(
        self,
        question: str,
        contexts: list[SearchResult],
        model: str | None = None,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> Generator[str, None, tuple[str, dict[str, int]]]:
        """Stream grounded answer text deltas and return (model_used, usage) upon completion."""
        selected_model = model or self.model
        messages = _build_rag_messages(
            question=question,
            contexts=contexts,
            system_prompt=system_prompt,
            history=history,
        )

        stream = self.client.chat.completions.create(
            model=selected_model,
            temperature=self.temperature,
            max_tokens=max_tokens if max_tokens is not None else self.max_tokens,
            messages=messages,  # type: ignore[arg-type]
            stream=True,
            stream_options={"include_usage": True},
        )

        model_used = selected_model
        usage: dict[str, int] = {}

        for chunk in stream:
            if getattr(chunk, "model", None):
                model_used = chunk.model
            if getattr(chunk, "usage", None) is not None:
                usage = _extract_usage(chunk.usage)
            choices = getattr(chunk, "choices", None) or []
            if choices:
                delta_obj = getattr(choices[0], "delta", None)
                content = getattr(delta_obj, "content", None) if delta_obj is not None else None
                if content:
                    yield content

        return model_used, usage

    def rewrite_query(
        self,
        question: str,
        history: list[dict[str, str]],
        model: str | None = None,
    ) -> str:
        """Rewrite a multi-turn follow-up question into a standalone search query."""
        trimmed_history = _trim_history(history)
        if not trimmed_history:
            return question

        selected_model = model or self.model
        history_lines = [f"{m['role'].capitalize()}: {m['content']}" for m in trimmed_history]
        user_prompt = (
            "Conversation history:\n"
            + "\n".join(history_lines)
            + f"\n\nLatest question: {question}\n\nStandalone search query:"
        )

        try:
            response = self.client.chat.completions.create(
                model=selected_model,
                temperature=0.0,
                max_tokens=128,
                messages=[
                    {"role": "system", "content": QUERY_REWRITE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            rewritten = (response.choices[0].message.content or "").strip().strip("\"'")
            return rewritten or question
        except Exception:
            logger.warning("Query rewrite failed; falling back to original question", exc_info=True)
            return question
