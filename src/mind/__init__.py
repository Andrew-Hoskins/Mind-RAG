"""Mind — Modular RAG Pipeline with Docling, BGE-M3 + BM25, Qdrant Hybrid RRF, and OpenRouter."""

from mind.config import Settings, get_settings
from mind.pipeline import MindPipeline

__all__ = ["MindPipeline", "Settings", "get_settings"]
__version__ = "0.1.0"
