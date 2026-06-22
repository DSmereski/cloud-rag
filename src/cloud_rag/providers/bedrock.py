"""
AWS Bedrock provider — lazy boto3 import, credential-gated.

boto3 is NOT imported at module level. It is imported inside __init__
only when CLOUD_RAG_PROVIDER=bedrock AND AWS_BEDROCK_ENABLED=true.
This means the package imports cleanly with zero cloud SDKs installed.

Required environment variables:
  CLOUD_RAG_PROVIDER=bedrock
  AWS_BEDROCK_ENABLED=true          (explicit opt-in — prevents accidental billing)
  AWS_DEFAULT_REGION                (e.g. us-east-1)
  AWS_ACCESS_KEY_ID
  AWS_SECRET_ACCESS_KEY
  BEDROCK_LLM_MODEL_ID              (e.g. anthropic.claude-3-haiku-20240307-v1:0)
  BEDROCK_EMBED_MODEL_ID            (e.g. amazon.titan-embed-text-v1)

boto3 is listed in requirements.txt as OPTIONAL — do not pip-install it
unless you intend to use this provider with real AWS credentials.
"""

from __future__ import annotations

import json
import os
from typing import List

from .base import EmbeddingProvider, LLMProvider

_OPT_IN_VAR = "AWS_BEDROCK_ENABLED"


def _require_opt_in() -> None:
    if os.environ.get(_OPT_IN_VAR, "").lower() not in ("1", "true", "yes"):
        raise RuntimeError(
            "BedrockProvider requires explicit opt-in to avoid accidental billing. "
            f"Set {_OPT_IN_VAR}=true and ensure AWS credentials are configured."
        )


class BedrockLLMProvider(LLMProvider):
    """
    Generates text via Amazon Bedrock's InvokeModel API.

    Raises RuntimeError if the opt-in env var is not set or boto3 is missing.
    Network calls are made ONLY inside generate(), never at import time.
    """

    def __init__(
        self,
        model_id: str | None = None,
        region: str | None = None,
    ) -> None:
        _require_opt_in()
        try:
            import boto3  # lazy — only when opted-in  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "boto3 is not installed. Install it with: pip install boto3"
            ) from exc
        self._model_id = model_id or os.environ.get(
            "BEDROCK_LLM_MODEL_ID", "anthropic.claude-3-haiku-20240307-v1:0"
        )
        self._client = boto3.client(
            "bedrock-runtime",
            region_name=region or os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
        )

    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        body = json.dumps(
            {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            }
        )
        response = self._client.invoke_model(
            modelId=self._model_id,
            body=body,
            contentType="application/json",
            accept="application/json",
        )
        result = json.loads(response["body"].read())
        return result["content"][0]["text"]


class BedrockEmbeddingProvider(EmbeddingProvider):
    """
    Embeds text via Amazon Titan Embed on Bedrock.
    """

    _DIM = 1536  # Titan Embed v1 output dimension

    def __init__(
        self,
        model_id: str | None = None,
        region: str | None = None,
    ) -> None:
        _require_opt_in()
        try:
            import boto3  # lazy  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError("boto3 is not installed. Install it with: pip install boto3") from exc
        self._model_id = model_id or os.environ.get(
            "BEDROCK_EMBED_MODEL_ID", "amazon.titan-embed-text-v1"
        )
        self._client = boto3.client(
            "bedrock-runtime",
            region_name=region or os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
        )

    @property
    def dimension(self) -> int:
        return self._DIM

    def embed(self, text: str) -> List[float]:
        body = json.dumps({"inputText": text})
        response = self._client.invoke_model(
            modelId=self._model_id,
            body=body,
            contentType="application/json",
            accept="application/json",
        )
        result = json.loads(response["body"].read())
        return result["embedding"]
