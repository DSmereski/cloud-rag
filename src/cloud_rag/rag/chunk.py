"""
Text chunking utilities — pure stdlib, no external dependencies.

Supports character-based chunking with configurable overlap so that
context is preserved across chunk boundaries (important for RAG quality).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class Chunk:
    """A single text chunk with provenance metadata."""

    text: str
    source: str                   # original document path/name
    chunk_index: int              # position within the source document
    char_start: int               # absolute char offset in the source
    char_end: int
    metadata: dict = field(default_factory=dict, compare=False, hash=False)

    def __str__(self) -> str:
        return f"[{self.source}#{self.chunk_index}] {self.text[:80]}..."


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 400,
    overlap: int = 80,
    metadata: dict | None = None,
) -> List[Chunk]:
    """
    Split *text* into overlapping character-based chunks.

    Args:
        text:        Source text to split.
        source:      Identifier for the document (filename, URL, etc.).
        chunk_size:  Maximum characters per chunk.
        overlap:     Characters of overlap between consecutive chunks.
        metadata:    Optional key-value pairs propagated to every Chunk.

    Returns:
        List of Chunk objects in document order.
    """
    if not text.strip():
        return []
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if overlap < 0:
        raise ValueError(f"overlap must be non-negative, got {overlap}")
    if overlap >= chunk_size:
        raise ValueError(f"overlap ({overlap}) must be less than chunk_size ({chunk_size})")

    meta = metadata or {}
    chunks: List[Chunk] = []
    step = chunk_size - overlap
    start = 0
    idx = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        slice_text = text[start:end].strip()
        if slice_text:
            chunks.append(
                Chunk(
                    text=slice_text,
                    source=source,
                    chunk_index=idx,
                    char_start=start,
                    char_end=end,
                    metadata=meta,
                )
            )
            idx += 1
        start += step

    return chunks
