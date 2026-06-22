"""
Provider registry — selects LLM + Embedding providers from CLOUD_RAG_PROVIDER.

Supported values (set via environment variable):
  mock    — MockLLMProvider + MockEmbeddingProvider (default, offline, free)
  local   — OllamaLLMProvider + DeterministicEmbedding (local Ollama required)
  bedrock — BedrockLLMProvider + BedrockEmbeddingProvider (AWS credentials + opt-in)
  vertex  — VertexLLMProvider + VertexEmbeddingProvider (GCP credentials + opt-in)

Cloud providers raise RuntimeError at construction time if the explicit
opt-in env var is not set, preventing accidental billing.
"""

from __future__ import annotations

import os
from typing import Tuple

from .base import EmbeddingProvider, LLMProvider

_PROVIDER_KEY = "CLOUD_RAG_PROVIDER"


def get_provider(name: str | None = None) -> Tuple[LLMProvider, EmbeddingProvider]:
    """
    Return (LLMProvider, EmbeddingProvider) for *name* (or $CLOUD_RAG_PROVIDER).

    Defaults to 'mock' so the package works offline with no credentials.
    """
    provider = (name or os.environ.get(_PROVIDER_KEY, "mock")).lower().strip()

    if provider == "mock":
        from .mock import MockEmbeddingProvider, MockLLMProvider  # noqa: PLC0415

        return MockLLMProvider(), MockEmbeddingProvider()

    if provider == "local":
        from .local import DeterministicEmbedding, OllamaLLMProvider  # noqa: PLC0415

        return OllamaLLMProvider(), DeterministicEmbedding()

    if provider == "bedrock":
        from .bedrock import BedrockEmbeddingProvider, BedrockLLMProvider  # noqa: PLC0415

        return BedrockLLMProvider(), BedrockEmbeddingProvider()

    if provider == "vertex":
        from .vertex import VertexEmbeddingProvider, VertexLLMProvider  # noqa: PLC0415

        return VertexLLMProvider(), VertexEmbeddingProvider()

    raise ValueError(
        f"Unknown provider '{provider}'. "
        "Valid choices: mock, local, bedrock, vertex"
    )
