"""
Google Cloud Vertex AI provider — lazy SDK import, credential-gated.

google-cloud-aiplatform is NOT imported at module level. It is imported
inside __init__ only when CLOUD_RAG_PROVIDER=vertex AND GCP_VERTEX_ENABLED=true.

Required environment variables:
  CLOUD_RAG_PROVIDER=vertex
  GCP_VERTEX_ENABLED=true           (explicit opt-in — prevents accidental billing)
  GOOGLE_CLOUD_PROJECT              GCP project id
  VERTEX_LOCATION                   (e.g. us-central1)
  VERTEX_LLM_MODEL                  (e.g. gemini-1.5-pro-002)
  VERTEX_EMBED_MODEL                (e.g. text-embedding-004)

Authenticate offline with:
  gcloud auth application-default login
or set GOOGLE_APPLICATION_CREDENTIALS to a service-account key file.

google-cloud-aiplatform is listed in requirements.txt as OPTIONAL.
"""

from __future__ import annotations

import os
from typing import List

from .base import EmbeddingProvider, LLMProvider

_OPT_IN_VAR = "GCP_VERTEX_ENABLED"


def _require_opt_in() -> None:
    if os.environ.get(_OPT_IN_VAR, "").lower() not in ("1", "true", "yes"):
        raise RuntimeError(
            "VertexProvider requires explicit opt-in to avoid accidental billing. "
            f"Set {_OPT_IN_VAR}=true and ensure GCP credentials are configured."
        )


class VertexLLMProvider(LLMProvider):
    """
    Generates text via Vertex AI Gemini models.

    Raises RuntimeError if the opt-in env var is missing or the SDK is absent.
    """

    def __init__(
        self,
        model: str | None = None,
        project: str | None = None,
        location: str | None = None,
    ) -> None:
        _require_opt_in()
        try:
            import vertexai  # lazy  # noqa: PLC0415
            from vertexai.generative_models import GenerativeModel  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "google-cloud-aiplatform is not installed. "
                "Install it with: pip install google-cloud-aiplatform"
            ) from exc

        _project = project or os.environ.get("GOOGLE_CLOUD_PROJECT", "")
        _location = location or os.environ.get("VERTEX_LOCATION", "us-central1")
        vertexai.init(project=_project, location=_location)
        self._model = GenerativeModel(
            model or os.environ.get("VERTEX_LLM_MODEL", "gemini-1.5-flash-002")
        )

    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        from vertexai.generative_models import GenerationConfig  # lazy  # noqa: PLC0415

        response = self._model.generate_content(
            prompt,
            generation_config=GenerationConfig(max_output_tokens=max_tokens),
        )
        return response.text


class VertexEmbeddingProvider(EmbeddingProvider):
    """
    Embeds text via Vertex AI text-embedding models.
    """

    _DIM = 768  # text-embedding-004 default

    def __init__(
        self,
        model: str | None = None,
        project: str | None = None,
        location: str | None = None,
    ) -> None:
        _require_opt_in()
        try:
            import vertexai  # lazy  # noqa: PLC0415
            from vertexai.language_models import TextEmbeddingModel  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "google-cloud-aiplatform is not installed. "
                "Install it with: pip install google-cloud-aiplatform"
            ) from exc

        _project = project or os.environ.get("GOOGLE_CLOUD_PROJECT", "")
        _location = location or os.environ.get("VERTEX_LOCATION", "us-central1")
        vertexai.init(project=_project, location=_location)
        self._model = TextEmbeddingModel.from_pretrained(
            model or os.environ.get("VERTEX_EMBED_MODEL", "text-embedding-004")
        )

    @property
    def dimension(self) -> int:
        return self._DIM

    def embed(self, text: str) -> List[float]:
        embeddings = self._model.get_embeddings([text])
        return embeddings[0].values
