# syntax=docker/dockerfile:1

FROM python:3.13-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /uvx /bin/

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Pre-download FastEmbed dense, sparse BM25, and cross-encoder reranker ONNX models before copying src
RUN mkdir -p /app/.cache/fastembed && \
    HF_HUB_DISABLE_XET=1 /app/.venv/bin/python -c "from fastembed import TextEmbedding, SparseTextEmbedding; from fastembed.rerank.cross_encoder import TextCrossEncoder; TextEmbedding(model_name='BAAI/bge-small-en-v1.5'); SparseTextEmbedding(model_name='Qdrant/bm25'); TextCrossEncoder(model_name='Xenova/ms-marco-MiniLM-L-6-v2')"

COPY src ./src
RUN uv sync --frozen --no-dev


FROM python:3.13-slim AS runtime

RUN groupadd --gid 10001 evidenceflow && \
    useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin evidenceflow

WORKDIR /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed

COPY --from=builder --chown=evidenceflow:evidenceflow /app/.venv /app/.venv
COPY --from=builder --chown=evidenceflow:evidenceflow /app/.cache/fastembed /app/.cache/fastembed
COPY --chown=evidenceflow:evidenceflow src ./src
COPY --chown=evidenceflow:evidenceflow migrations ./migrations
COPY --chown=evidenceflow:evidenceflow data/processed/ ./data/processed/

USER evidenceflow

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=600s --retries=5 \
    CMD ["python", "-c", "import urllib.request; r = urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3); assert r.status == 200"]

CMD ["python", "-m", "evidenceflow.bootstrap"]
