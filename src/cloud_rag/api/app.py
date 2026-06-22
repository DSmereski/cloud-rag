"""
Optional FastAPI layer — POST /ingest and POST /query.

This file is NOT imported by the core package. It is only used when you
run `uvicorn cloud_rag.api.app:app`. FastAPI and uvicorn are listed in
requirements.txt as OPTIONAL and must be installed separately.

If FastAPI is not installed, importing this module raises ImportError with
a clear message rather than a cryptic AttributeError.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "FastAPI is not installed. Install it with: pip install fastapi uvicorn\n"
        "The core RAG pipeline works without FastAPI."
    ) from exc

from ..providers.registry import get_provider
from ..rag.pipeline import InputGuardError, RagPipeline

# --------------------------------------------------------------------------- #
# App setup                                                                    #
# --------------------------------------------------------------------------- #
app = FastAPI(
    title="cloud-rag",
    description="Provider-agnostic RAG microservice (Bedrock / Vertex / mock)",
    version="1.0.0",
)

# Initialise pipeline from env — default provider is 'mock' (offline, free)
_llm, _embedder = get_provider(os.environ.get("CLOUD_RAG_PROVIDER", "mock"))
_pipeline = RagPipeline(_llm, _embedder)


# --------------------------------------------------------------------------- #
# Request / Response models                                                    #
# --------------------------------------------------------------------------- #
class IngestRequest(BaseModel):
    documents: Dict[str, str] = Field(
        ...,
        description="Mapping of {document_name: text_content}",
        example={"policy.md": "# Policy\nAll employees must ..."},
    )


class IngestResponse(BaseModel):
    chunks_ingested: int
    message: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: Optional[int] = Field(default=4, ge=1, le=20)


class CitedSource(BaseModel):
    source: str
    chunk_index: int
    score: float


class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    citations: List[CitedSource]


# --------------------------------------------------------------------------- #
# Endpoints                                                                    #
# --------------------------------------------------------------------------- #
@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest) -> IngestResponse:
    """Chunk and embed documents into the in-memory vector store."""
    count = _pipeline.ingest(req.documents)
    return IngestResponse(
        chunks_ingested=count,
        message=f"Ingested {count} chunks from {len(req.documents)} document(s).",
    )


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    """Retrieve relevant chunks and return a cited answer."""
    try:
        result = _pipeline.query(req.question, top_k=req.top_k)
    except InputGuardError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    citations = [
        CitedSource(
            source=sc.chunk.source,
            chunk_index=sc.chunk.chunk_index,
            score=round(sc.score, 4),
        )
        for sc in result.top_chunks
    ]
    return QueryResponse(
        answer=result.answer,
        sources=result.sources,
        citations=citations,
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks_in_store": _pipeline.chunk_count}
