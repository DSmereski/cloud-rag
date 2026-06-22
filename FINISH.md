# FINISH — Taking cloud-rag Live

This checklist covers everything needed to graduate from the free offline demo
to real cloud inference on AWS Bedrock or GCP Vertex AI, plus an optional
Docker deploy and the exact resume bullet this unlocks.

---

## A. AWS Bedrock

### 1. Create IAM credentials

1. Open the AWS Console → IAM → Users → Create user.
2. Attach the managed policy `AmazonBedrockFullAccess` (or a scoped custom
   policy that allows `bedrock:InvokeModel` on the model ARNs you need).
3. Under Security credentials → Create access key → Application running outside AWS.
4. Save `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`.

### 2. Request Bedrock model access

1. Console → Amazon Bedrock → Model access (left sidebar).
2. Click **Manage model access**.
3. Enable:
   - `Anthropic Claude 3 Haiku` (or your preferred Claude model)
   - `Amazon Titan Embeddings V1`
4. Submit. Access is usually granted within minutes.

### 3. Set environment variables and run

```bash
export CLOUD_RAG_PROVIDER=bedrock
export AWS_BEDROCK_ENABLED=true
export AWS_DEFAULT_REGION=us-east-1
export AWS_ACCESS_KEY_ID=<your-key>
export AWS_SECRET_ACCESS_KEY=<your-secret>
export BEDROCK_LLM_MODEL_ID=anthropic.claude-3-haiku-20240307-v1:0
export BEDROCK_EMBED_MODEL_ID=amazon.titan-embed-text-v1

pip install boto3
python -m cloud_rag.cli demo
```

### 4. Verify

```bash
python -c "
from cloud_rag.providers.bedrock import BedrockLLMProvider, BedrockEmbeddingProvider
llm = BedrockLLMProvider()
embed = BedrockEmbeddingProvider()
print('LLM:', llm.generate('Say hello in one word.'))
print('Embed dim:', len(embed.embed('test')))
"
```

---

## B. GCP Vertex AI

### 1. Create or select a GCP project

```bash
gcloud projects create my-cloud-rag --name="cloud-rag demo"
gcloud config set project my-cloud-rag
```

### 2. Enable the Vertex AI API

```bash
gcloud services enable aiplatform.googleapis.com
```

### 3. Authenticate with Application Default Credentials

```bash
gcloud auth application-default login
```

Or set `GOOGLE_APPLICATION_CREDENTIALS` to a downloaded service-account key JSON.

### 4. Set environment variables and run

```bash
export CLOUD_RAG_PROVIDER=vertex
export GCP_VERTEX_ENABLED=true
export GOOGLE_CLOUD_PROJECT=my-cloud-rag
export VERTEX_LOCATION=us-central1
export VERTEX_LLM_MODEL=gemini-1.5-flash-002
export VERTEX_EMBED_MODEL=text-embedding-004

pip install google-cloud-aiplatform
python -m cloud_rag.cli demo
```

### 5. Verify

```bash
python -c "
from cloud_rag.providers.vertex import VertexLLMProvider, VertexEmbeddingProvider
llm = VertexLLMProvider()
embed = VertexEmbeddingProvider()
print('LLM:', llm.generate('Say hello in one word.'))
print('Embed dim:', len(embed.embed('test')))
"
```

---

## C. Optional — Docker deploy

```dockerfile
# Dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY . .
# Core runs without any installs; add cloud SDKs as needed:
# RUN pip install --no-cache-dir boto3             # for Bedrock
# RUN pip install --no-cache-dir google-cloud-aiplatform  # for Vertex
# RUN pip install --no-cache-dir fastapi uvicorn   # for REST API
ENV CLOUD_RAG_PROVIDER=mock
EXPOSE 8000
CMD ["python", "-m", "cloud_rag.cli", "demo"]
```

```bash
docker build -t cloud-rag .
docker run --rm \
  -e CLOUD_RAG_PROVIDER=bedrock \
  -e AWS_BEDROCK_ENABLED=true \
  -e AWS_DEFAULT_REGION=us-east-1 \
  -e AWS_ACCESS_KEY_ID=$AWS_ACCESS_KEY_ID \
  -e AWS_SECRET_ACCESS_KEY=$AWS_SECRET_ACCESS_KEY \
  cloud-rag
```

For the FastAPI REST server:

```bash
docker run --rm -p 8000:8000 \
  -e CLOUD_RAG_PROVIDER=bedrock \
  -e AWS_BEDROCK_ENABLED=true \
  ... \
  cloud-rag \
  uvicorn cloud_rag.api.app:app --host 0.0.0.0 --port 8000
```

---

## D. Resume bullet (unlock after going live on at least one cloud)

> **Cloud RAG Microservice** — Built a provider-abstracted RAG pipeline in Python
> supporting AWS Bedrock (Claude + Titan Embed) and GCP Vertex AI (Gemini +
> text-embedding-004) behind a common interface, with an in-memory cosine-similarity
> vector store, character-based chunking with overlap, input validation guards, and
> citation-backed answers. Runs fully offline on a mock provider (zero cost) and
> switches to cloud via an env var opt-in to prevent accidental billing.
> Demonstrated on [Bedrock | Vertex] with end-to-end query latency of ~Xms.

Fill in the bracketed items after your first live run.
