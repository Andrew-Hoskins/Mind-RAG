"""Local cross-encoder reranker for two-stage retrieval precision."""

from __future__ import annotations

from typing import Any, Protocol

from mind.embeddings.bge import _resolve_device
from mind.models import SearchResult


class Reranker(Protocol):
    """Protocol for second-stage rerankers."""

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_k: int,
    ) -> list[SearchResult]: ...


class CrossEncoderReranker:
    """Two-stage cross-encoder reranker (defaults to BAAI/bge-reranker-v2-m3)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str = "auto",
        batch_size: int = 32,
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self._model: Any | None = None

    @property
    def model(self) -> Any:
        """Lazily load the SentenceTransformers CrossEncoder (fp16 on MPS/CUDA, capped length)."""
        if self._model is None:
            import torch
            from sentence_transformers import CrossEncoder

            resolved_device = _resolve_device(self.device)
            model_kwargs: dict[str, Any] = {}
            if resolved_device in ("mps", "cuda"):
                model_kwargs["dtype"] = torch.float16

            self._model = CrossEncoder(
                self.model_name,
                device=resolved_device,
                max_length=self.max_length,
                model_kwargs=model_kwargs or None,
            )
        return self._model

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_k: int,
    ) -> list[SearchResult]:
        """Score (query, chunk) pairs jointly and return the top_k highest-scoring results."""
        if not results or top_k <= 0:
            return []

        # Score query against section-prefixed text so heading context informs relevance.
        pairs = [(query, r.contextual_text) for r in results]
        raw_scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        rescored: list[SearchResult] = []
        for item, new_score in zip(results, raw_scores, strict=True):
            updated_extra = dict(item.extra)
            updated_extra["retrieval_score"] = item.score
            rescored.append(
                item.model_copy(
                    update={
                        "score": float(new_score),
                        "extra": updated_extra,
                    }
                )
            )

        rescored.sort(key=lambda r: r.score, reverse=True)
        return rescored[:top_k]
