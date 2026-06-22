"""
Tests for provider registry and cloud-provider error gating.

All tests are offline. Cloud providers must raise RuntimeError cleanly
when the opt-in env var is absent — no network calls, no SDK required.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest

from cloud_rag.providers.registry import get_provider
from cloud_rag.providers.mock import MockLLMProvider, MockEmbeddingProvider
from cloud_rag.providers.local import DeterministicEmbedding, OllamaLLMProvider


# --------------------------------------------------------------------------- #
# Registry tests                                                               #
# --------------------------------------------------------------------------- #
class TestRegistry:
    def test_default_is_mock(self, monkeypatch):
        monkeypatch.delenv("CLOUD_RAG_PROVIDER", raising=False)
        llm, embed = get_provider()
        assert isinstance(llm, MockLLMProvider)
        assert isinstance(embed, MockEmbeddingProvider)

    def test_explicit_mock(self):
        llm, embed = get_provider("mock")
        assert isinstance(llm, MockLLMProvider)
        assert isinstance(embed, MockEmbeddingProvider)

    def test_explicit_local(self):
        llm, embed = get_provider("local")
        assert isinstance(llm, OllamaLLMProvider)
        assert isinstance(embed, DeterministicEmbedding)

    def test_unknown_provider_raises(self):
        with pytest.raises(ValueError, match="Unknown provider"):
            get_provider("openai")

    def test_env_var_selects_provider(self, monkeypatch):
        monkeypatch.setenv("CLOUD_RAG_PROVIDER", "mock")
        llm, _ = get_provider()
        assert isinstance(llm, MockLLMProvider)


# --------------------------------------------------------------------------- #
# Bedrock gating — must raise WITHOUT opt-in or SDK                           #
# --------------------------------------------------------------------------- #
class TestBedrockGating:
    def test_raises_without_opt_in(self, monkeypatch):
        monkeypatch.delenv("AWS_BEDROCK_ENABLED", raising=False)
        from cloud_rag.providers.bedrock import BedrockLLMProvider, BedrockEmbeddingProvider

        with pytest.raises(RuntimeError, match="opt-in"):
            BedrockLLMProvider()

        with pytest.raises(RuntimeError, match="opt-in"):
            BedrockEmbeddingProvider()

    def test_raises_without_sdk_even_with_opt_in(self, monkeypatch):
        """
        When opt-in is set but boto3 is not installed, a clear RuntimeError
        with install instructions must be raised (never an ImportError bubble).
        """
        monkeypatch.setenv("AWS_BEDROCK_ENABLED", "true")
        # If boto3 is actually installed in this environment, skip — we can
        # only test the missing-SDK path when it is absent.
        try:
            import boto3  # noqa: F401
            pytest.skip("boto3 is installed; cannot test missing-SDK path")
        except ImportError:
            pass

        from cloud_rag.providers.bedrock import BedrockLLMProvider

        with pytest.raises(RuntimeError, match="boto3 is not installed"):
            BedrockLLMProvider()

    def test_module_imports_without_boto3(self):
        """
        The bedrock module must be importable (for documentation/inspection)
        without boto3 being installed. The guard fires only at construction.
        """
        import importlib
        # This should NOT raise ImportError
        mod = importlib.import_module("cloud_rag.providers.bedrock")
        assert hasattr(mod, "BedrockLLMProvider")


# --------------------------------------------------------------------------- #
# Vertex gating — must raise WITHOUT opt-in or SDK                            #
# --------------------------------------------------------------------------- #
class TestVertexGating:
    def test_raises_without_opt_in(self, monkeypatch):
        monkeypatch.delenv("GCP_VERTEX_ENABLED", raising=False)
        from cloud_rag.providers.vertex import VertexLLMProvider, VertexEmbeddingProvider

        with pytest.raises(RuntimeError, match="opt-in"):
            VertexLLMProvider()

        with pytest.raises(RuntimeError, match="opt-in"):
            VertexEmbeddingProvider()

    def test_raises_without_sdk_even_with_opt_in(self, monkeypatch):
        monkeypatch.setenv("GCP_VERTEX_ENABLED", "true")
        try:
            import vertexai  # noqa: F401
            pytest.skip("google-cloud-aiplatform is installed; cannot test missing-SDK path")
        except ImportError:
            pass

        from cloud_rag.providers.vertex import VertexLLMProvider

        with pytest.raises(RuntimeError, match="google-cloud-aiplatform is not installed"):
            VertexLLMProvider()

    def test_module_imports_without_sdk(self):
        import importlib
        mod = importlib.import_module("cloud_rag.providers.vertex")
        assert hasattr(mod, "VertexLLMProvider")


# --------------------------------------------------------------------------- #
# Local provider tests (offline, no Ollama required)                          #
# --------------------------------------------------------------------------- #
class TestLocalProviders:
    def test_deterministic_embedding_stable(self):
        embed = DeterministicEmbedding(dimension=64)
        v1 = embed.embed("hello world")
        v2 = embed.embed("hello world")
        assert v1 == v2

    def test_deterministic_embedding_dimension(self):
        embed = DeterministicEmbedding(dimension=128)
        v = embed.embed("test text")
        assert len(v) == 128

    def test_ollama_provider_raises_cleanly_without_server(self):
        """OllamaLLMProvider must raise RuntimeError (not URLError) when unreachable."""
        provider = OllamaLLMProvider(base_url="http://127.0.0.1:19999")  # no server here
        with pytest.raises(RuntimeError, match="Ollama not reachable"):
            provider.generate("ping")
