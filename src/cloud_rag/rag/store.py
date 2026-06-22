"""
In-memory vector store with pure-Python cosine similarity search.

No numpy, faiss, or external dependencies required.
Falls back to numpy dot product if numpy happens to be available
(faster for large corpora), but the pure-Python path is always the default.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

from .chunk import Chunk

# Optional numpy speedup — never required
try:
    import numpy as _np  # type: ignore[import]

    _NUMPY = True
except ImportError:
    _NUMPY = False


def _cosine_pure(a: List[float], b: List[float]) -> float:
    """Pure-Python cosine similarity. Both vectors are assumed L2-normalised."""
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    # If providers normalise their output the norms are 1.0; guard anyway.
    norm_a = math.sqrt(sum(x * x for x in a)) or 1.0
    norm_b = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (norm_a * norm_b)


def _cosine(a: List[float], b: List[float]) -> float:
    if _NUMPY:
        va = _np.array(a, dtype=_np.float32)
        vb = _np.array(b, dtype=_np.float32)
        denom = (_np.linalg.norm(va) * _np.linalg.norm(vb)) or 1.0
        return float(_np.dot(va, vb) / denom)
    return _cosine_pure(a, b)


@dataclass
class ScoredChunk:
    """A retrieval result with its cosine similarity score."""

    chunk: Chunk
    score: float

    def __repr__(self) -> str:
        return f"ScoredChunk(score={self.score:.4f}, source={self.chunk.source!r})"


class VectorStore:
    """
    Thread-unsafe in-memory vector store (suitable for demos and tests).

    For production, replace with a persistent backend (pgvector, Pinecone,
    Weaviate, etc.) while keeping this interface intact — the pipeline
    depends only on add() and search().
    """

    def __init__(self) -> None:
        self._entries: List[Tuple[Chunk, List[float]]] = []

    def __len__(self) -> int:
        return len(self._entries)

    def add(self, chunk: Chunk, embedding: List[float]) -> None:
        """Store a chunk with its pre-computed embedding vector."""
        self._entries.append((chunk, embedding))

    def search(self, query_embedding: List[float], top_k: int = 5) -> List[ScoredChunk]:
        """
        Return the *top_k* most similar chunks by cosine similarity.

        Returns fewer than *top_k* results if the store contains fewer entries.
        """
        if not self._entries:
            return []
        scored = [
            ScoredChunk(chunk=chunk, score=_cosine(query_embedding, emb))
            for chunk, emb in self._entries
        ]
        scored.sort(key=lambda sc: sc.score, reverse=True)
        return scored[:top_k]

    def clear(self) -> None:
        """Remove all entries (useful between test cases)."""
        self._entries = []
