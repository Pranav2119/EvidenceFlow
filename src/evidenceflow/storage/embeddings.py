"""
embeddings.py: Dual-provider embedding generator supporting local FastEmbed and Gemini API.
"""

import math
import os
from typing import Any, Dict, List, Tuple
from evidenceflow.config import get_settings


# --- FastEmbed lazy singleton (unchanged) ---
_fastembed_model = None


def _get_fastembed_model():
    global _fastembed_model
    if _fastembed_model is None:
        from fastembed import TextEmbedding

        raw_threads = (os.getenv("FASTEMBED_THREADS") or "").strip()
        threads = int(raw_threads) if raw_threads and int(raw_threads) > 0 else None
        _fastembed_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5", threads=threads)
    return _fastembed_model


# --- Gemini client lazy singleton (D2-1: avoids re-creating HTTP client per batch) ---
_gemini_client = None

# Gemini embedding API safe sub-batch size (D2-3: API has per-request content limits)
_GEMINI_EMBED_BATCH_SIZE = 20


def _get_gemini_client():
    global _gemini_client
    if _gemini_client is None:
        from google import genai
        settings = get_settings()
        _gemini_client = genai.Client(api_key=settings.require_gemini_key())
    return _gemini_client


def get_vector_dimension() -> int:
    """Returns the vector dimensionality for the active provider."""
    settings = get_settings()
    if settings.EMBEDDING_PROVIDER == "fastembed":
        return 384
    elif settings.EMBEDDING_PROVIDER == "gemini":
        return 768
    else:
        raise ValueError(f"Unknown EMBEDDING_PROVIDER: {settings.EMBEDDING_PROVIDER}")


def get_embeddings(texts: List[str]) -> List[List[float]]:
    """
    Generates dense vector embeddings for a list of texts using the active provider.
    """
    if not texts:
        return []

    settings = get_settings()

    if settings.EMBEDDING_PROVIDER == "fastembed":
        model = _get_fastembed_model()
        batch_sz = max(1, int(os.getenv("FASTEMBED_BATCH_SIZE", "16")))
        if len(texts) <= 4:
            return [vec.tolist() for vec in model.embed(texts, batch_size=batch_sz)]
        # Sort by text length to avoid padding short chunks to a single long chunk, then restore order
        indexed = sorted(enumerate(texts), key=lambda item: len(item[1]))
        sorted_texts = [item[1] for item in indexed]
        sorted_vecs = [vec.tolist() for vec in model.embed(sorted_texts, batch_size=batch_sz)]
        ordered: List[List[float]] = [[]] * len(texts)
        for (orig_idx, _), vec in zip(indexed, sorted_vecs):
            ordered[orig_idx] = vec
        return ordered

    elif settings.EMBEDDING_PROVIDER == "gemini":
        # D2-1: reuse cached client; D2-2: model from config; D2-3: sub-batch to stay under API limits
        client = _get_gemini_client()
        model_name = settings.GEMINI_EMBEDDING_MODEL
        all_embeddings: List[List[float]] = []
        for i in range(0, len(texts), _GEMINI_EMBED_BATCH_SIZE):
            sub_batch = texts[i : i + _GEMINI_EMBED_BATCH_SIZE]
            response = client.models.embed_content(
                model=model_name,
                contents=sub_batch,
            )
            all_embeddings.extend(item.values for item in response.embeddings)
        return all_embeddings

    else:
        raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {settings.EMBEDDING_PROVIDER}")


def get_embedding(text: str) -> List[float]:
    """Generates embedding for a single text."""
    return get_embeddings([text])[0]


# --- Sparse BM25 & Cross-Encoder Reranker lazy singletons (Phase 5) ---
_sparse_models: Dict[str, Any] = {}
_rerank_models: Dict[str, Any] = {}


def _get_sparse_model(model_name: str | None = None) -> Any:
    settings = get_settings()
    name = model_name or getattr(settings, "SPARSE_EMBEDDING_MODEL", "Qdrant/bm25")
    if name not in _sparse_models:
        from fastembed import SparseTextEmbedding

        raw_threads = (os.getenv("FASTEMBED_THREADS") or "").strip()
        threads = int(raw_threads) if raw_threads and int(raw_threads) > 0 else None
        _sparse_models[name] = SparseTextEmbedding(model_name=name, threads=threads)
    return _sparse_models[name]


def get_sparse_embeddings(texts: List[str]) -> List[Tuple[List[int], List[float]]]:
    """Generates Qdrant sparse (indices, values) vectors for a list of texts."""
    if not texts:
        return []
    model = _get_sparse_model()
    return [
        (vec.indices.tolist(), vec.values.tolist())
        for vec in model.embed(texts)
    ]


def get_sparse_embedding(text: str) -> Tuple[List[int], List[float]]:
    """Generates Qdrant sparse (indices, values) vector for a single query text."""
    model = _get_sparse_model()
    vec = next(iter(model.query_embed(text)))
    return vec.indices.tolist(), vec.values.tolist()


def _get_reranker(model_name: str | None = None) -> Any:
    settings = get_settings()
    name = model_name or getattr(settings, "RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
    if name not in _rerank_models:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        raw_threads = (os.getenv("FASTEMBED_THREADS") or "").strip()
        threads = int(raw_threads) if raw_threads and int(raw_threads) > 0 else None
        _rerank_models[name] = TextCrossEncoder(model_name=name, threads=threads)
    return _rerank_models[name]


def _sigmoid(logit: float) -> float:
    if logit >= 0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def rerank_passages(query: str, passages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Reranks candidate passages using a local FastEmbed cross-encoder.
    Attaches `rerank_logit` and calibrated `rerank_score` (sigmoid in [0, 1]) on copies,
    returning passages sorted by descending rerank score.
    """
    if not passages:
        return []
    reranker = _get_reranker()
    docs = [str(p.get("content", "")) for p in passages]
    logits = [float(s) for s in reranker.rerank(query, docs)]
    ranked: List[Dict[str, Any]] = []
    for passage, logit in zip(passages, logits):
        item = dict(passage)
        item["rerank_logit"] = round(logit, 6)
        item["rerank_score"] = round(_sigmoid(logit), 6)
        ranked.append(item)
    ranked.sort(key=lambda item: item["rerank_score"], reverse=True)
    return ranked
