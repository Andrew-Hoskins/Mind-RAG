"""Pydantic request and response schemas for the Mind FastAPI server."""

from __future__ import annotations

from typing import Any

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from mind.models import SearchMode


class ChatMessage(BaseModel):
    """A single chat turn supporting plain text or OpenAI multipart content."""

    model_config = ConfigDict(extra="ignore")

    role: str
    content: str | list[Any] = ""

    def text_content(self) -> str:
        """Normalize plain string or OpenAI content-part list into plain text."""
        if isinstance(self.content, str):
            return self.content
        parts: list[str] = []
        for item in self.content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)


class OpenAIChatCompletionRequest(BaseModel):
    """OpenAI-compatible /v1/chat/completions request body."""

    model_config = ConfigDict(extra="allow")

    model: str = "mind-rag"
    messages: list[ChatMessage] = Field(default_factory=list)
    stream: bool = False
    user: str | None = None
    max_tokens: int | None = None
    top_k: int | None = Field(default=None, gt=0, le=50)
    filename: str | None = None


class ChatStreamRequest(BaseModel):
    """Request payload for the Mind Web UI SSE streaming endpoint."""

    messages: list[ChatMessage] = Field(min_length=1)
    filename: str | None = None
    search_mode: SearchMode = "hybrid"
    rerank: bool = False
    top_k: int = Field(default=5, gt=0, le=50)
    user: str = "local"


class EvalRequest(BaseModel):
    """Optional parameters for triggering retrieval evaluation via POST /api/eval."""

    mode: SearchMode = Field(
        default="hybrid",
        validation_alias=AliasChoices("mode", "search_mode"),
    )
    rerank: bool = False
    top_k: int = Field(default=5, gt=0, le=50)
    dataset: str = "evals/nutrition_eval.json"


class HealthResponse(BaseModel):
    """Response payload for GET /api/health."""

    status: str
    collection: str
    points_count: int


class FileSummary(BaseModel):
    """Document inventory entry returned by GET /api/files."""

    filename: str
    chunks: int
    tokens: int
    pages: list[int]
    sections: list[str]
    indexed: bool
    in_data_dir: bool


class FilesResponse(BaseModel):
    """Response payload for GET /api/files."""

    files: list[FileSummary]
    total_files: int
