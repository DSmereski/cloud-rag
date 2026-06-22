"""
cloud-rag — provider-abstracted RAG microservice.

Supports: mock (offline), local (Ollama), AWS Bedrock, GCP Vertex AI.
Cloud providers require explicit env opt-in; the package imports with stdlib only.
"""

__version__ = "1.0.0"
__all__ = ["__version__"]
