"""OpenRouter LLM client using the OpenAI-compatible Chat Completions API."""

from __future__ import annotations

from typing import Protocol

from openai import OpenAI

from mind.models import SearchResult

DEFAULT_SYSTEM_PROMPT = """You are Mind, a precise research assistant answering questions strictly from the provided document context.

Guidelines:
- Ground your answer in the retrieved context blocks below.
- Cite sources inline using their bracketed numbers, e.g. [1], [2].
- When referencing tables or structured data, preserve exact figures and units.
- If the provided context does not contain enough information to answer the question, state clearly what is missing rather than guessing.
"""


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
    ) -> tuple[str, str, dict[str, int]]:
        """Generate a grounded answer via OpenRouter and return (answer, model_used, usage)."""
        selected_model = model or self.model
        context_block = format_context_blocks(contexts)
        user_message = (
            f"Context:\n{context_block}\n\n"
            f"Question: {question}\n\n"
            "Answer clearly and cite your sources using [1], [2], etc."
        )

        response = self.client.chat.completions.create(
            model=selected_model,
            temperature=self.temperature,
            max_tokens=max_tokens if max_tokens is not None else self.max_tokens,
            messages=[
                {"role": "system", "content": system_prompt or DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
        )

        answer = (response.choices[0].message.content or "").strip()
        usage: dict[str, int] = {}
        if response.usage is not None:
            usage = {
                "prompt_tokens": int(response.usage.prompt_tokens or 0),
                "completion_tokens": int(response.usage.completion_tokens or 0),
                "total_tokens": int(response.usage.total_tokens or 0),
            }

        return answer, response.model or selected_model, usage
