"""
Tests for the RAG pipeline using MockProvider + MockEmbeddingProvider.

All tests are offline and make no network calls. No external packages required.
Run with: pytest tests/ -v
Or directly: python -m pytest tests/ -v
"""

from __future__ import annotations

import sys
import os

# Ensure the src directory is on the path when running without pip install
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest

from cloud_rag.providers.mock import MockEmbeddingProvider, MockLLMProvider
from cloud_rag.rag.chunk import Chunk, chunk_text
from cloud_rag.rag.pipeline import InputGuardError, RagAnswer, RagPipeline
from cloud_rag.rag.store import VectorStore


# --------------------------------------------------------------------------- #
# Chunking tests                                                               #
# --------------------------------------------------------------------------- #
class TestChunking:
    def test_basic_split(self):
        text = "A" * 1000
        chunks = chunk_text(text, source="test.txt", chunk_size=200, overlap=50)
        assert len(chunks) > 1
        for c in chunks:
            assert len(c.text) <= 200
            assert c.source == "test.txt"

    def test_overlap_preserved(self):
        text = "Hello " * 100  # 600 chars
        chunks = chunk_text(text, source="overlap_test.txt", chunk_size=100, overlap=20)
        # Each consecutive pair should share some content via overlap
        for i in range(len(chunks) - 1):
            end_of_a = chunks[i].char_end
            start_of_b = chunks[i + 1].char_start
            # Overlap means start_of_b < end_of_a
            assert start_of_b < end_of_a, "Consecutive chunks should overlap"

    def test_empty_text_returns_empty(self):
        assert chunk_text("   ", source="empty.txt") == []

    def test_small_text_single_chunk(self):
        text = "Short document."
        chunks = chunk_text(text, source="small.txt", chunk_size=400)
        assert len(chunks) == 1
        assert chunks[0].text == text

    def test_chunk_index_sequential(self):
        text = "word " * 200
        chunks = chunk_text(text, source="seq.txt", chunk_size=100, overlap=10)
        for expected_idx, chunk in enumerate(chunks):
            assert chunk.chunk_index == expected_idx

    def test_invalid_chunk_size_raises(self):
        with pytest.raises(ValueError, match="chunk_size"):
            chunk_text("some text", source="x", chunk_size=0)

    def test_overlap_ge_chunk_size_raises(self):
        with pytest.raises(ValueError, match="overlap"):
            chunk_text("some text", source="x", chunk_size=50, overlap=50)


# --------------------------------------------------------------------------- #
# Vector store tests                                                           #
# --------------------------------------------------------------------------- #
class TestVectorStore:
    def _make_chunk(self, text: str, source: str = "doc.txt", idx: int = 0) -> Chunk:
        return Chunk(text=text, source=source, chunk_index=idx, char_start=0, char_end=len(text))

    def test_empty_search_returns_empty(self):
        store = VectorStore()
        result = store.search([0.1, 0.2, 0.3])
        assert result == []

    def test_single_entry_returned(self):
        store = VectorStore()
        chunk = self._make_chunk("hello world")
        store.add(chunk, [1.0, 0.0, 0.0])
        results = store.search([1.0, 0.0, 0.0], top_k=1)
        assert len(results) == 1
        assert results[0].chunk.text == "hello world"

    def test_top_k_limits_results(self):
        store = VectorStore()
        embedder = MockEmbeddingProvider()
        for i in range(10):
            chunk = self._make_chunk(f"document {i}", idx=i)
            store.add(chunk, embedder.embed(f"document {i}"))
        results = store.search(embedder.embed("document 5"), top_k=3)
        assert len(results) <= 3

    def test_results_sorted_by_score_descending(self):
        store = VectorStore()
        store.add(self._make_chunk("best match", idx=0), [1.0, 0.0])
        store.add(self._make_chunk("ok match", idx=1), [0.8, 0.6])
        store.add(self._make_chunk("poor match", idx=2), [0.0, 1.0])
        results = store.search([1.0, 0.0], top_k=3)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_clear_removes_all_entries(self):
        store = VectorStore()
        chunk = self._make_chunk("hello")
        store.add(chunk, [1.0, 0.0])
        assert len(store) == 1
        store.clear()
        assert len(store) == 0


# --------------------------------------------------------------------------- #
# MockEmbedding tests                                                          #
# --------------------------------------------------------------------------- #
class TestMockEmbedding:
    def test_deterministic(self):
        embedder = MockEmbeddingProvider()
        v1 = embedder.embed("hello world")
        v2 = embedder.embed("hello world")
        assert v1 == v2

    def test_different_texts_different_vectors(self):
        embedder = MockEmbeddingProvider()
        v1 = embedder.embed("cats")
        v2 = embedder.embed("dogs")
        assert v1 != v2

    def test_correct_dimension(self):
        embedder = MockEmbeddingProvider(dimension=32)
        v = embedder.embed("test")
        assert len(v) == 32

    def test_normalised(self):
        import math
        embedder = MockEmbeddingProvider()
        v = embedder.embed("normalisation check")
        norm = math.sqrt(sum(x * x for x in v))
        assert abs(norm - 1.0) < 1e-6


# --------------------------------------------------------------------------- #
# Full pipeline tests                                                          #
# --------------------------------------------------------------------------- #
class TestRagPipeline:
    def _make_pipeline(self) -> RagPipeline:
        return RagPipeline(MockLLMProvider(), MockEmbeddingProvider(), chunk_size=200, chunk_overlap=40, top_k=3)

    def test_ingest_returns_chunk_count(self):
        pipeline = self._make_pipeline()
        docs = {"a.txt": "word " * 100, "b.txt": "phrase " * 80}
        n = pipeline.ingest(docs)
        assert n > 0
        assert pipeline.chunk_count == n

    def test_query_returns_rag_answer(self):
        pipeline = self._make_pipeline()
        pipeline.ingest({"policy.txt": "Remote work is allowed up to 3 days per week."})
        result = pipeline.query("How many days can I work remotely?")
        assert isinstance(result, RagAnswer)
        assert result.answer
        assert result.sources

    def test_citation_sources_populated(self):
        pipeline = self._make_pipeline()
        pipeline.ingest({
            "remote_policy.txt": "Employees may work remotely three days per week.",
            "leave_policy.txt": "Annual leave is 15 days.",
        })
        result = pipeline.query("remote work days")
        assert len(result.sources) >= 1
        assert all(isinstance(s, str) for s in result.sources)

    def test_top_chunks_present(self):
        pipeline = self._make_pipeline()
        pipeline.ingest({"faq.txt": "The 401k match is 4 percent. Health coverage starts on first of month."})
        result = pipeline.query("401k match")
        assert len(result.top_chunks) >= 1
        for sc in result.top_chunks:
            assert sc.score >= 0.0

    def test_query_before_ingest_raises(self):
        pipeline = self._make_pipeline()
        with pytest.raises(RuntimeError, match="No documents ingested"):
            pipeline.query("anything")

    def test_retrieval_relevance(self):
        """
        The chunk most relevant to the query should score higher than
        an unrelated chunk. This validates that cosine similarity + the
        MockEmbedding's hash-based determinism produce meaningful rankings.
        """
        pipeline = self._make_pipeline()
        pipeline.ingest({
            "remote.txt": "Remote work is permitted three days per week for eligible employees.",
            "security.txt": "All passwords must be at least 14 characters long.",
        })
        result = pipeline.query("How many days remote work are allowed?")
        top_source = result.top_chunks[0].chunk.source
        # The remote.txt chunk should be retrieved over security.txt
        assert top_source == "remote.txt", (
            f"Expected 'remote.txt' as top source, got '{top_source}'. "
            f"Scores: {[(sc.chunk.source, sc.score) for sc in result.top_chunks]}"
        )


# --------------------------------------------------------------------------- #
# Input guard tests                                                            #
# --------------------------------------------------------------------------- #
class TestInputGuard:
    def _pipeline_with_docs(self) -> RagPipeline:
        p = RagPipeline(MockLLMProvider(), MockEmbeddingProvider())
        p.ingest({"doc.txt": "Some content for testing the input guard."})
        return p

    def test_empty_query_rejected(self):
        pipeline = self._pipeline_with_docs()
        with pytest.raises(InputGuardError, match="empty"):
            pipeline.query("")

    def test_whitespace_only_query_rejected(self):
        pipeline = self._pipeline_with_docs()
        with pytest.raises(InputGuardError, match="empty"):
            pipeline.query("   \n\t  ")

    def test_oversized_query_rejected(self):
        pipeline = self._pipeline_with_docs()
        with pytest.raises(InputGuardError, match="long"):
            pipeline.query("x" * 2001)

    def test_max_length_query_accepted(self):
        pipeline = self._pipeline_with_docs()
        result = pipeline.query("x" * 2000)  # exactly at the limit
        assert result is not None

    def test_valid_query_passes(self):
        pipeline = self._pipeline_with_docs()
        result = pipeline.query("What is in the document?")
        assert isinstance(result, RagAnswer)
