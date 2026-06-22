"""
RAG pipeline — ingest documents, retrieve relevant chunks, generate cited answers.

Responsible-AI guards are applied at the query boundary:
  - Empty queries are rejected immediately.
  - Oversized queries (>2000 chars) are rejected to prevent prompt-injection
    via excessively long inputs that could overflow context or extract data.
  - PII note: in a production deployment, queries should be logged to an
    append-only audit store (NOT to general application logs) and scrubbed
    of PII before storage. See README for details.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..providers.base import EmbeddingProvider, LLMProvider
from .chunk import Chunk, chunk_text
from .store import ScoredChunk, VectorStore

# --------------------------------------------------------------------------- #
# Input validation constants                                                    #
# --------------------------------------------------------------------------- #
_MAX_QUERY_CHARS = 2_000
_MAX_DOC_CHARS = 500_000  # guard against ingesting huge files accidentally


class InputGuardError(ValueError):
    """Raised when a query or document fails input validation."""


def _validate_query(query: str) -> None:
    """
    Responsible-AI input guard — applied at the query boundary.

    Rejects:
      - Empty or whitespace-only queries.
      - Queries exceeding _MAX_QUERY_CHARS (prompt-injection mitigation).
    """
    if not query or not query.strip():
        raise InputGuardError("Query must not be empty.")
    if len(query) > _MAX_QUERY_CHARS:
        raise InputGuardError(
            f"Query too long ({len(query)} chars). Maximum allowed: {_MAX_QUERY_CHARS}. "
            "Oversized inputs are rejected to prevent prompt-injection attacks."
        )


# --------------------------------------------------------------------------- #
# Result dataclass                                                              #
# --------------------------------------------------------------------------- #
@dataclass
class RagAnswer:
    """The structured result returned by RagPipeline.query()."""

    answer: str
    sources: List[str]          # deduplicated source document names
    top_chunks: List[ScoredChunk]
    query: str
    metadata: Dict = field(default_factory=dict)

    def pretty(self) -> str:
        """Human-readable, citation-included answer string."""
        citation_block = "\n".join(
            f"  [{i+1}] {sc.chunk.source} (chunk #{sc.chunk.chunk_index}, "
            f"score={sc.score:.3f})"
            for i, sc in enumerate(self.top_chunks)
        )
        return (
            f"Answer:\n{self.answer}\n\n"
            f"Citations:\n{citation_block}"
        )


# --------------------------------------------------------------------------- #
# Pipeline                                                                      #
# --------------------------------------------------------------------------- #
class RagPipeline:
    """
    End-to-end RAG pipeline backed by injected provider interfaces.

    Usage:
        llm, embed = get_provider("mock")
        pipeline = RagPipeline(llm, embed)
        pipeline.ingest({"doc1": "text..."})
        result = pipeline.query("What is ...?")
        print(result.pretty())
    """

    def __init__(
        self,
        llm: LLMProvider,
        embedder: EmbeddingProvider,
        chunk_size: int = 400,
        chunk_overlap: int = 80,
        top_k: int = 4,
    ) -> None:
        self._llm = llm
        self._embedder = embedder
        self._store = VectorStore()
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._top_k = top_k

    # ------------------------------------------------------------------ #
    # Ingestion                                                            #
    # ------------------------------------------------------------------ #
    def ingest(self, documents: Dict[str, str]) -> int:
        """
        Chunk and embed *documents*, adding them to the vector store.

        Args:
            documents: Mapping of {name/path: text_content}.

        Returns:
            Total number of chunks ingested.
        """
        total = 0
        for source, text in documents.items():
            if not text or not text.strip():
                continue
            if len(text) > _MAX_DOC_CHARS:
                # Truncate with a warning rather than silently bloating the store.
                print(f"WARNING: {source!r} truncated to {_MAX_DOC_CHARS} chars.")
                text = text[:_MAX_DOC_CHARS]
            chunks: List[Chunk] = chunk_text(
                text,
                source=source,
                chunk_size=self._chunk_size,
                overlap=self._chunk_overlap,
            )
            for chunk in chunks:
                embedding = self._embedder.embed(chunk.text)
                self._store.add(chunk, embedding)
                total += 1
        return total

    # ------------------------------------------------------------------ #
    # Retrieval + Generation                                               #
    # ------------------------------------------------------------------ #
    def query(self, question: str, top_k: Optional[int] = None) -> RagAnswer:
        """
        Retrieve relevant chunks and generate a cited answer.

        Args:
            question: The user's question.
            top_k:    Override the pipeline default top-k.

        Returns:
            RagAnswer with .answer and .sources populated.

        Raises:
            InputGuardError: If the query is empty or oversized.
            RuntimeError:    If no documents have been ingested.
        """
        _validate_query(question)
        if len(self._store) == 0:
            raise RuntimeError("No documents ingested. Call ingest() first.")

        k = top_k or self._top_k
        q_embedding = self._embedder.embed(question)
        results: List[ScoredChunk] = self._store.search(q_embedding, top_k=k)

        context = self._build_context(results)
        prompt = self._build_prompt(question, context)
        answer_text = self._llm.generate(prompt)

        sources = list(dict.fromkeys(sc.chunk.source for sc in results))
        return RagAnswer(
            answer=answer_text,
            sources=sources,
            top_chunks=results,
            query=question,
        )

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #
    def _build_context(self, results: List[ScoredChunk]) -> str:
        parts = []
        for i, sc in enumerate(results, 1):
            parts.append(
                f"[{i}] Source: {sc.chunk.source} | Chunk #{sc.chunk.chunk_index}\n"
                f"{sc.chunk.text}"
            )
        return "\n\n".join(parts)

    def _build_prompt(self, question: str, context: str) -> str:
        return (
            "You are a helpful assistant. Answer the QUESTION using ONLY "
            "the information in the CONTEXT below. "
            "If the context does not contain enough information, say so. "
            "Always reference which source(s) support your answer.\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"QUESTION: {question}"
        )

    @property
    def chunk_count(self) -> int:
        """Total number of chunks currently in the store."""
        return len(self._store)
