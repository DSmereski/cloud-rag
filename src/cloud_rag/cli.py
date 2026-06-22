"""
cloud_rag CLI — stdlib only, no external packages required.

Usage:
    python -m cloud_rag.cli demo          Run the offline demo (mock provider)
    python -m cloud_rag.cli demo --local  Run against local Ollama (must be running)
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys


def _load_sample_docs() -> dict[str, str]:
    """Load all .md and .txt files from the sample_docs/ directory."""
    repo_root = pathlib.Path(__file__).resolve().parent.parent.parent
    sample_dir = repo_root / "sample_docs"
    docs: dict[str, str] = {}
    for ext in ("*.md", "*.txt"):
        for path in sorted(sample_dir.glob(ext)):
            docs[path.name] = path.read_text(encoding="utf-8")
    return docs


def _separator(char: str = "-", width: int = 60) -> str:
    return char * width


def run_demo(provider: str = "mock") -> None:
    # Lazy import — keeps the import chain stdlib-only if provider=="mock"
    from .providers.registry import get_provider
    from .rag.pipeline import InputGuardError, RagPipeline

    print(_separator("="))
    print("  cloud-rag  |  Provider-Abstracted RAG Demo")
    print(f"  Provider  :  {provider}")
    print(_separator("="))

    # ---------- ingest -------------------------------------------------------
    docs = _load_sample_docs()
    if not docs:
        print("ERROR: No documents found in sample_docs/. Run from the repo root.")
        sys.exit(1)

    print(f"\nLoading {len(docs)} sample documents...")
    for name in docs:
        print(f"  - {name}")

    llm, embedder = get_provider(provider)
    pipeline = RagPipeline(llm, embedder, chunk_size=400, chunk_overlap=80, top_k=3)
    n_chunks = pipeline.ingest(docs)
    print(f"\nIngested {n_chunks} chunks into vector store.")

    # ---------- query loop ---------------------------------------------------
    demo_questions = [
        "What is the remote work policy?",
        "How do employees request time off?",
        "What are the data security requirements?",
    ]

    for question in demo_questions:
        print("\n" + _separator())
        print(f"Q: {question}")
        print(_separator())
        try:
            result = pipeline.query(question)
            print(result.pretty())
        except InputGuardError as exc:
            print(f"[InputGuardError] {exc}")

    # ---------- guard demo ---------------------------------------------------
    print("\n" + _separator("="))
    print("  Input Guard Demo")
    print(_separator("="))

    bad_queries = [
        ("", "empty query"),
        ("x" * 2001, "oversized query (2001 chars)"),
    ]
    for bad_q, label in bad_queries:
        try:
            pipeline.query(bad_q)
        except InputGuardError as exc:
            print(f"[BLOCKED — {label}]: {exc}")

    print("\n" + _separator("="))
    print("  Demo complete. All answers are grounded in sample_docs/.")
    print(_separator("="))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="cloud-rag CLI — provider-agnostic RAG demo"
    )
    sub = parser.add_subparsers(dest="command")

    demo_cmd = sub.add_parser("demo", help="Run the offline demo")
    demo_cmd.add_argument(
        "--provider",
        default=os.environ.get("CLOUD_RAG_PROVIDER", "mock"),
        choices=["mock", "local", "bedrock", "vertex"],
        help="Provider to use (default: mock)",
    )

    args = parser.parse_args(argv)

    if args.command == "demo":
        run_demo(provider=args.provider)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
