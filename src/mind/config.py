"""Configuration management for Mind RAG pipeline."""

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # OpenRouter LLM settings
    openrouter_api_key: str = Field(default="", description="OpenRouter API key")
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1",
        description="OpenRouter OpenAI-compatible base URL",
    )
    openrouter_model: str = Field(
        default="openai/gpt-4o-mini",
        description="OpenRouter model identifier",
    )
    openrouter_site_url: str = Field(
        default="http://localhost",
        description="Optional HTTP-Referer header for OpenRouter rankings",
    )
    openrouter_app_name: str = Field(
        default="Mind RAG Pipeline",
        description="Optional X-Title header for OpenRouter rankings",
    )
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=4096, gt=0)
    llm_timeout_seconds: float = Field(
        default=60.0,
        gt=0,
        description="HTTP request timeout in seconds for OpenRouter calls",
    )
    llm_max_retries: int = Field(
        default=3,
        ge=0,
        description="Automatic retries with exponential backoff on 429/5xx/network errors",
    )

    # Embedding settings (BGE-M3, 1024-dim, 8192-token context)
    embedding_model: str = Field(
        default="BAAI/bge-m3",
        description="SentenceTransformers embedding model name",
    )
    embedding_dim: int = Field(default=1024, description="Embedding vector dimension")
    embedding_device: Literal["auto", "cpu", "cuda", "mps"] = Field(
        default="auto",
        description="Torch device for local embeddings",
    )
    embedding_batch_size: int = Field(default=32, gt=0)
    bge_query_instruction: str = Field(
        default="",
        description="Optional retrieval instruction prepended to queries (empty for BGE-M3)",
    )
    hf_token: str = Field(
        default="",
        description="Optional Hugging Face Hub token for authenticated model downloads",
    )

    # Chunking settings (500 tokens, 15% overlap -> 75 tokens, min 50 tokens)
    chunk_size_tokens: int = Field(default=500, gt=0)
    chunk_overlap_ratio: float = Field(default=0.15, ge=0.0, lt=1.0)
    min_chunk_tokens: int = Field(
        default=50,
        ge=0,
        description="Merge non-table chunks smaller than this into an adjacent chunk (0 = disabled)",
    )
    tiktoken_encoding: str = Field(default="cl100k_base")

    # Qdrant Vector Database settings
    qdrant_url: str = Field(
        default="",
        description="Remote Qdrant URL (e.g. http://localhost:6333). Empty uses local disk.",
    )
    qdrant_api_key: str = Field(default="", description="Optional Qdrant Cloud API key")
    qdrant_path: Path = Field(
        default=Path("./data/qdrant"),
        description="Local persistent Qdrant storage directory when qdrant_url is unset",
    )
    qdrant_collection: str = Field(default="mind_documents")

    # Retrieval settings
    top_k: int = Field(default=5, gt=0)
    sparse_score_threshold: float = Field(
        default=0.0,
        ge=0.0,
        # Old SCORE_THRESHOLD name still accepted for backward compatibility.
        validation_alias=AliasChoices(
            "sparse_score_threshold",
            "SPARSE_SCORE_THRESHOLD",
            "score_threshold",
            "SCORE_THRESHOLD",
        ),
        description=(
            "Minimum raw BM25 score for sparse search (0 = disabled). Not applied to dense "
            "or hybrid search, whose scores use different scales. BM25 scores are unbounded."
        ),
    )
    sparse_relative_threshold: float = Field(
        default=0.4,
        ge=0.0,
        lt=1.0,
        description=(
            "Drop sparse BM25 results scoring below ratio * max_score (0 = disabled). "
            "Adapts automatically to query length."
        ),
    )
    search_mode: Literal["hybrid", "dense", "sparse"] = Field(
        default="hybrid",
        description="Retrieval mode: hybrid (dense + BM25 RRF), dense, or sparse (BM25)",
    )
    hybrid_prefetch_limit: int = Field(
        default=20,
        gt=0,
        description="Candidate limit per branch (dense & sparse) before RRF fusion",
    )

    # Reranker settings (two-stage cross-encoder precision)
    enable_reranker: bool = Field(
        default=False,
        description="Enable local cross-encoder reranking after initial Qdrant retrieval",
    )
    reranker_model: str = Field(
        default="BAAI/bge-reranker-v2-m3",
        description="SentenceTransformers CrossEncoder model for reranking",
    )
    reranker_candidates: int = Field(
        default=20,
        gt=0,
        description="Number of candidates retrieved from Qdrant before cross-encoder reranking",
    )
    reranker_max_length: int = Field(
        default=512,
        gt=0,
        description="Max token length per (query, chunk) pair in the cross-encoder reranker",
    )

    # FastAPI server & audit settings
    api_host: str = Field(
        default="127.0.0.1",
        description="Bind host for the Mind FastAPI server (127.0.0.1 for local dev; use 0.0.0.0 in Docker)",
    )
    api_port: int = Field(
        default=8000,
        gt=0,
        le=65535,
        description="Bind port for the Mind FastAPI server",
    )
    cors_origins: str = Field(
        default="http://localhost:8000,http://127.0.0.1:8000,http://localhost:3000,http://127.0.0.1:3000",
        description="Comma-separated list of allowed CORS origins",
    )
    audit_log_path: Path = Field(
        default=Path("./data/audit_log.jsonl"),
        description="Local JSONL audit log file recording all RAG queries and citations",
    )
    enable_query_rewrite: bool = Field(
        default=True,
        description="Rewrite multi-turn follow-up questions into standalone retrieval queries",
    )

    @computed_field
    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @computed_field
    @property
    def chunk_overlap_tokens(self) -> int:
        """Compute token overlap from chunk size and overlap ratio (default: 75)."""
        return round(self.chunk_size_tokens * self.chunk_overlap_ratio)

    def model_post_init(self, context: Any, /) -> None:
        """Export HF_TOKEN to process env so huggingface_hub, Docling, and BGE pick it up."""
        if self.hf_token and not os.environ.get("HF_TOKEN"):
            os.environ["HF_TOKEN"] = self.hf_token


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
