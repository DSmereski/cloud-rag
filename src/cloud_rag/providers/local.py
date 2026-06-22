"""
Local providers — Ollama LLM (HTTP/stdlib) + deterministic embedding.

No external packages required: urllib.request is used for HTTP.
Ollama must be running at http://localhost:11434 for OllamaLLMProvider;
DeterministicEmbedding is always available offline.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import urllib.error
import urllib.request
from typing import List

from .base import EmbeddingProvider, LLMProvider


class DeterministicEmbedding(EmbeddingProvider):
    """
    SHA-256 + word-level TF weighting — fast, offline, and deterministic.

    Yields better retrieval signal than the pure-hash mock by treating
    short repeated words as higher weight, approximating TF heuristics.
    """

    _DIM = 128

    def __init__(self, dimension: int = _DIM) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, text: str) -> List[float]:
        words = text.lower().split()
        # Build a per-word hash contribution
        counts: dict[str, int] = {}
        for w in words:
            counts[w] = counts.get(w, 0) + 1

        vec = [0.0] * self._dimension
        for word, freq in counts.items():
            seed = hashlib.sha256(word.encode()).digest()
            # Map each 4-byte chunk to a dimension bucket
            for j in range(0, min(len(seed), 32), 4):
                idx = struct.unpack(">I", seed[j : j + 4])[0] % self._dimension
                val = struct.unpack(">I", seed[j : j + 4])[0] / 0xFFFFFFFF
                vec[idx] += freq * val

        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


class OllamaLLMProvider(LLMProvider):
    """
    Calls a local Ollama server (http://localhost:11434) using stdlib urllib.

    Set CLOUD_RAG_PROVIDER=local to use this provider.
    Raises RuntimeError with a clear message if Ollama is unreachable.
    """

    def __init__(self, model: str = "llama3", base_url: str = "http://localhost:11434") -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")

    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        url = f"{self._base_url}/api/generate"
        payload = json.dumps(
            {"model": self._model, "prompt": prompt, "stream": False, "options": {"num_predict": max_tokens}}
        ).encode()
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode())
                return data.get("response", "")
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Ollama not reachable at {self._base_url}. "
                "Start Ollama with `ollama serve` and ensure the model is pulled."
            ) from exc
