"""Native BM25 sparse vector encoder for Qdrant hybrid search (with Qdrant Modifier.IDF)."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")

_ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "for",
        "from",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "me",
        "more",
        "most",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "s",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "t",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)


@dataclass(frozen=True)
class SparseEmbedding:
    """Sparse vector representation (sorted term indices and BM25 weights)."""

    indices: list[int]
    values: list[float]

    @property
    def is_empty(self) -> bool:
        return len(self.indices) == 0


class SparseEmbedder(Protocol):
    """Protocol for sparse lexical encoders used in hybrid search."""

    def embed_documents(self, texts: list[str]) -> list[SparseEmbedding]: ...

    def embed_query(self, query: str) -> SparseEmbedding: ...


def _hash_token(token: str) -> int:
    """Deterministically hash a token to a 32-bit unsigned integer for Qdrant sparse indices."""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


class BM25SparseEmbedder:
    """Lightweight, deterministic BM25 sparse encoder paired with Qdrant's `Modifier.IDF`.

    Documents are encoded with BM25 term-frequency saturation weights; queries are encoded
    with unit term weights so Qdrant computes exact collection-wide IDF dynamically.
    """

    def __init__(
        self,
        k1: float = 1.2,
        b: float = 0.75,
        avgdl: float = 256.0,
        stopwords: frozenset[str] = _ENGLISH_STOPWORDS,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.avgdl = avgdl
        self.stopwords = stopwords

    def tokenize(self, text: str) -> list[str]:
        """Extract normalized lexical tokens while preserving numbers and hyphenated terms."""
        raw_tokens = _TOKEN_RE.findall(text.lower())
        tokens: list[str] = []
        for tok in raw_tokens:
            if tok in self.stopwords:
                continue
            if len(tok) == 1 and not tok.isdigit():
                continue
            tokens.append(tok)
        return tokens

    def embed_document(self, text: str) -> SparseEmbedding:
        """Encode a single document chunk using BM25 TF saturation."""
        tokens = self.tokenize(text)
        if not tokens:
            return SparseEmbedding(indices=[], values=[])

        doc_len = len(tokens)
        counts = Counter(tokens)
        norm = 1.0 - self.b + self.b * (doc_len / max(self.avgdl, 1.0))

        weights_by_idx: dict[int, float] = {}
        for token, tf in counts.items():
            idx = _hash_token(token)
            weight = (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)
            weights_by_idx[idx] = weights_by_idx.get(idx, 0.0) + float(weight)

        sorted_items = sorted(weights_by_idx.items())
        return SparseEmbedding(
            indices=[idx for idx, _ in sorted_items],
            values=[val for _, val in sorted_items],
        )

    def embed_documents(self, texts: list[str]) -> list[SparseEmbedding]:
        """Encode a batch of document chunks into BM25 sparse vectors."""
        return [self.embed_document(t) for t in texts]

    def embed_query(self, query: str) -> SparseEmbedding:
        """Encode a query with unit weights for Qdrant's dynamic IDF scoring."""
        tokens = self.tokenize(query)
        if not tokens:
            return SparseEmbedding(indices=[], values=[])

        unique_indices = sorted({_hash_token(tok) for tok in tokens})
        return SparseEmbedding(
            indices=unique_indices,
            values=[1.0] * len(unique_indices),
        )
