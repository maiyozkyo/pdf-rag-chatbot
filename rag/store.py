"""FAISS-backed vector store with cosine similarity via L2-normalized inner product."""

from __future__ import annotations

from dataclasses import dataclass

import faiss
import numpy as np

from rag.chunker import Chunk


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk and its similarity score."""

    chunk: Chunk
    score: float


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize rows safely (zero vectors remain zero)."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return (vectors / safe_norms).astype(np.float32)


class VectorStore:
    """In-memory FAISS IndexFlatIP store using normalized embeddings."""

    def __init__(self) -> None:
        self._index: faiss.IndexFlatIP | None = None
        self._chunks: list[Chunk] = []
        self._dimension: int | None = None

    def __len__(self) -> int:
        return len(self._chunks)

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Add chunks and their corresponding embeddings to the index."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            return

        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError("embeddings must be a 2D sequence")

        dim = matrix.shape[1]
        if self._index is None:
            self._dimension = dim
            self._index = faiss.IndexFlatIP(dim)
        elif dim != self._dimension:
            raise ValueError(f"Expected embedding dimension {self._dimension}, got {dim}")

        normalized = _normalize(matrix)
        self._index.add(normalized)
        self._chunks.extend(chunks)

    def search(self, query_embedding: list[float], top_k: int = 4) -> list[SearchResult]:
        """Return the top_k most similar chunks ordered by descending score."""
        if self._index is None or not self._chunks or top_k <= 0:
            return []

        query = np.asarray([query_embedding], dtype=np.float32)
        if query.shape[1] != self._dimension:
            raise ValueError(
                f"Expected query dimension {self._dimension}, got {query.shape[1]}"
            )

        normalized_query = _normalize(query)
        k = min(top_k, len(self._chunks))
        scores, indices = self._index.search(normalized_query, k)

        results: list[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            results.append(SearchResult(chunk=self._chunks[int(idx)], score=float(score)))
        return results
