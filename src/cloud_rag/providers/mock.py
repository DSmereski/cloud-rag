"""
Mock providers — deterministic, offline, zero-cost.

Used for all tests and the default CLI demo so the package
runs without any cloud credentials or external services.
"""

from __future__ import annotations

import hashlib
import math
import re
import struct
from typing import List

from .base import EmbeddingProvider, LLMProvider


class MockEmbeddingProvider(EmbeddingProvider):
    """
    Deterministic LEXICAL embedding (token-hashing bag-of-words).

    Each token is hashed into several dimensions with term-frequency
    weighting, so texts that share words land near each other under
    cosine similarity. This produces genuine retrieval relevance
    offline — without a learned model — while staying fully
    deterministic and reproducible for tests.

    (A learned embedding model, e.g. Bedrock Titan or Vertex
    text-embedding, replaces this in the cloud providers.)
    """

    _DIM = 256  # larger space => fewer hash collisions => cleaner signal
    _BUCKETS_PER_TOKEN = 4

    def __init__(self, dimension: int = _DIM) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t]

    def embed(self, text: str) -> List[float]:
        vec = [0.0] * self._dimension
        for token in self._tokenize(text):
            digest = hashlib.sha256(token.encode()).digest()
            # Spread each token across several buckets so distinct tokens get
            # distinct footprints, while shared tokens overlap (drives cosine).
            for k in range(self._BUCKETS_PER_TOKEN):
                word = struct.unpack(">I", digest[k * 4 : k * 4 + 4])[0]
                idx = word % self._dimension
                weight = 0.5 + (word >> 24) / 255.0  # 0.5..1.5, deterministic
                vec[idx] += weight
        # L2-normalise so cosine similarity == dot product
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


class MockLLMProvider(LLMProvider):
    """
    Deterministic mock LLM that echoes a canned answer with the prompt prefix.

    Real answer construction is done in the pipeline; the LLM's job is just
    synthesis, so this stub is sufficient for proving the full pipeline works.
    """

    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        # Extract the context block the pipeline injects so the mock can
        # reference the source material — mirrors what a real LLM would do.
        if "CONTEXT:" in prompt:
            ctx_start = prompt.index("CONTEXT:") + len("CONTEXT:")
            ctx_end = prompt.index("QUESTION:") if "QUESTION:" in prompt else len(prompt)
            context_snippet = prompt[ctx_start:ctx_end].strip()
            question = ""
            if "QUESTION:" in prompt:
                question = prompt[prompt.index("QUESTION:") + len("QUESTION:"):].strip()
            # Build a grounded synthetic answer that references the context
            lines = [ln.strip() for ln in context_snippet.splitlines() if ln.strip()]
            first_sentence = lines[0] if lines else "No context available."
            return (
                f"Based on the provided documents: {first_sentence} "
                f"(This answer addresses: {question[:80]})"
            )
        return f"[mock] {prompt[:120]}"
