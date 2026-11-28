"""BGE-base (768-dim) embedding provider using SentenceTransformers."""

from __future__ import annotations

from typing import Any, Protocol


class Embedder(Protocol):
    """Protocol for embedding models used by Mind."""

    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


def _resolve_device(device: str) -> str:
    """Resolve 'auto' to the best available torch device (mps, cuda, or cpu)."""
    if device != "auto":
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


class BGEEmbedder:
    """BGE dense embedder (defaults to BAAI/bge-m3, 1024-dim, 8192-token context)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        dimension: int = 1024,
        device: str = "auto",
        batch_size: int = 32,
        query_instruction: str = "",
    ) -> None:
        self.model_name = model_name
        self.dimension = dimension
        self.device = device
        self.batch_size = batch_size
        self.query_instruction = query_instruction
        self._model: Any | None = None

    @property
    def model(self) -> Any:
        """Lazily load the SentenceTransformer model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            resolved_device = _resolve_device(self.device)
            self._model = SentenceTransformer(self.model_name, device=resolved_device)
            dim_fn = getattr(self._model, "get_embedding_dimension", None) or getattr(
                self._model, "get_sentence_embedding_dimension", None
            )
            detected_dim = dim_fn() if callable(dim_fn) else None
            if detected_dim is not None and int(detected_dim) != self.dimension:
                raise ValueError(
                    f"Model '{self.model_name}' produces {detected_dim}-dim vectors, "
                    f"expected {self.dimension}."
                )
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Encode document chunks into normalized 768-dim float vectors."""
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Encode a search query with BGE's retrieval instruction prefix."""
        formatted = f"{self.query_instruction}{query}" if self.query_instruction else query
        vector = self.model.encode(
            formatted,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()
