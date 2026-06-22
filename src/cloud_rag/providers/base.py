"""
Abstract base classes for LLM and Embedding providers.

All providers must implement these interfaces so the RAG pipeline
remains agnostic to the underlying cloud or local backend.
"""

from __future__ import annotations

import abc
from typing import List


class EmbeddingProvider(abc.ABC):
    """
    Contract for any embedding backend.

    embed() must be deterministic for the same text so that
    test assertions on cosine similarity are stable.
    """

    @abc.abstractmethod
    def embed(self, text: str) -> List[float]:
        """Return a fixed-length float vector representing *text*."""

    @property
    @abc.abstractmethod
    def dimension(self) -> int:
        """Embedding dimensionality (must be consistent across calls)."""


class LLMProvider(abc.ABC):
    """
    Contract for any text-generation backend.
    """

    @abc.abstractmethod
    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        """Generate a completion for *prompt* and return the response text."""
