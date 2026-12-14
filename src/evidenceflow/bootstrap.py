"""
bootstrap.py: Idempotent startup bootstrapper for EvidenceFlow AI.

Executes automatically on container start before launching the API server:
1. Ensures PostgreSQL target database exists and runs sequential SQL + LangGraph migrations.
2. Initializes idempotent Neo4j schema constraints, indexes, and Version nodes.
3. Indexes data/processed/chunks.jsonl into Qdrant ONLY when the collection is missing or empty.
4. Optionally launches the FastAPI Uvicorn server (replaced via os.execvp).
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import time
from typing import Any, Callable, Dict, Optional, TypeVar

from evidenceflow.config import get_settings
from evidenceflow.ingestion.index_qdrant import index_chunks, index_from_precomputed
from evidenceflow.memory.init_neo4j import init_neo4j_schema
from evidenceflow.observability.logging import configure_logging
from evidenceflow.storage import get_qdrant_client
from evidenceflow.storage.migrate_postgres import ensure_database_exists, run_migrations

logger = logging.getLogger(__name__)

T = TypeVar("T")


def _with_retry(
    step_name: str,
    fn: Callable[[], T],
    *,
    retries: int = 15,
    delay_seconds: float = 2.0,
) -> T:
    """Retries transient startup connections while dependent services warm up."""
    last_exc: Optional[Exception] = None
    for attempt in range(1, max(1, retries) + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= retries:
                break
            logger.warning(
                "Bootstrap step '%s' failed (attempt %d/%d): %s; retrying in %.1fs...",
                step_name,
                attempt,
                retries,
                exc,
                delay_seconds,
            )
            time.sleep(delay_seconds)
    assert last_exc is not None
    raise last_exc


def _resolve_repo_path(relative_path: str, explicit_path: Optional[Path] = None) -> Path:
    """Resolves migrations/data paths reliably across local dev editable installs and container WORKDIR."""
    if explicit_path is not None:
        return explicit_path
    cwd_candidate = Path.cwd() / relative_path
    if cwd_candidate.exists():
        return cwd_candidate
    pkg_candidate = Path(__file__).resolve().parents[2] / relative_path
    if pkg_candidate.exists():
        return pkg_candidate
    app_candidate = Path("/app") / relative_path
    if app_candidate.exists():
        return app_candidate
    return cwd_candidate


def _count_chunks_in_file(chunks_path: Path) -> int:
    """Counts non-empty chunk records in chunks.jsonl so partial interrupted indexing is detected."""
    if not chunks_path.exists():
        return 0
    with chunks_path.open("r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def _qdrant_needs_indexing(client: Any, collection_name: str, expected_count: int = 1) -> tuple[bool, int]:
    """Returns (needs_indexing, existing_points_count) including hybrid vector schema verification."""
    if not client.collection_exists(collection_name):
        return True, 0
    info = client.get_collection(collection_name)
    points_count = int(getattr(info, "points_count", 0) or 0)
    params = getattr(getattr(info, "config", None), "params", None)
    if params is not None:
        vectors = getattr(params, "vectors", None)
        sparse_vectors = getattr(params, "sparse_vectors", None)
        has_hybrid = isinstance(vectors, dict) and "dense" in vectors and isinstance(sparse_vectors, dict) and "sparse" in sparse_vectors
        # Only force recreate on real Qdrant collection schemas exposing params (leave simple mocks compatible)
        if vectors is not None and not has_hybrid:
            logger.info("Qdrant collection '%s' uses legacy single-vector schema; scheduling hybrid recreate.", collection_name)
            return True, points_count
    target = max(1, expected_count)
    return points_count < target, points_count


def bootstrap_dependencies(
    *,
    migrations_dir: Optional[Path] = None,
    chunks_file: Optional[Path] = None,
    vectors_file: Optional[Path] = None,
    retries: int = 15,
    retry_delay_seconds: float = 2.0,
) -> Dict[str, Any]:
    """
    Idempotently initializes Postgres, Neo4j, and Qdrant before serving API traffic.
    Safe to run multiple times across container restarts without duplicate data or errors.
    """
    settings = get_settings()
    resolved_migrations = _resolve_repo_path("migrations", migrations_dir)
    resolved_chunks = _resolve_repo_path("data/processed/chunks.jsonl", chunks_file)
    resolved_vectors = _resolve_repo_path("data/processed/chunks_fastembed_vectors.npz", vectors_file)

    # 1. PostgreSQL database + sequential migrations + LangGraph checkpointer setup
    def _setup_postgres() -> list[str]:
        ensure_database_exists(settings.POSTGRES_DB)
        return run_migrations(migrations_dir=resolved_migrations, dbname=settings.POSTGRES_DB)

    applied_migrations = _with_retry(
        "postgres_migrations",
        _setup_postgres,
        retries=retries,
        delay_seconds=retry_delay_seconds,
    )

    # 2. Neo4j constraints, indexes, and base Version nodes
    _with_retry(
        "neo4j_schema",
        init_neo4j_schema,
        retries=retries,
        delay_seconds=retry_delay_seconds,
    )

    # 3. Qdrant corpus indexing (ONLY if collection is missing, empty, or partially indexed)
    expected_chunks = _count_chunks_in_file(resolved_chunks)

    def _ensure_qdrant_indexed() -> tuple[bool, int]:
        client = get_qdrant_client()
        needs_index, existing_points = _qdrant_needs_indexing(
            client, settings.QDRANT_COLLECTION, expected_count=expected_chunks
        )
        if not needs_index:
            logger.info(
                "Qdrant collection '%s' already has %d points (expected %d); skipping indexing.",
                settings.QDRANT_COLLECTION,
                existing_points,
                expected_chunks,
            )
            return False, existing_points

        recreate_needed = False
        if existing_points > 0 and client.collection_exists(settings.QDRANT_COLLECTION):
            info = client.get_collection(settings.QDRANT_COLLECTION)
            params = getattr(getattr(info, "config", None), "params", None)
            vectors = getattr(params, "vectors", None) if params is not None else None
            sparse_vectors = getattr(params, "sparse_vectors", None) if params is not None else None
            if vectors is not None and not (
                isinstance(vectors, dict) and "dense" in vectors and isinstance(sparse_vectors, dict) and "sparse" in sparse_vectors
            ):
                recreate_needed = True

        logger.info(
            "Qdrant collection '%s' has %d/%d points; indexing corpus from %s (recreate=%s)...",
            settings.QDRANT_COLLECTION,
            existing_points,
            expected_chunks,
            resolved_chunks,
            recreate_needed,
        )
        uploaded_fast = index_from_precomputed(
            input_file=resolved_chunks,
            vectors_file=resolved_vectors,
            batch_size=256,
            recreate=recreate_needed,
        )
        if uploaded_fast is None:
            index_chunks(input_file=resolved_chunks, batch_size=32, recreate=recreate_needed)
        _, after_points = _qdrant_needs_indexing(
            client, settings.QDRANT_COLLECTION, expected_count=expected_chunks
        )
        return True, after_points

    qdrant_indexed, qdrant_points = _with_retry(
        "qdrant_index",
        _ensure_qdrant_indexed,
        retries=retries,
        delay_seconds=retry_delay_seconds,
    )

    summary = {
        "postgres_migrations": applied_migrations,
        "neo4j_initialized": True,
        "qdrant_indexed": qdrant_indexed,
        "qdrant_points": qdrant_points,
    }
    logger.info("Bootstrap completed cleanly: %s", summary)
    return summary


def warmup_runtime_models(*, run_dummy_query: bool = True) -> Dict[str, Any]:
    """
    Warms up all three FastEmbed ONNX models (dense, sparse BM25, cross-encoder reranker)
    and optionally runs one offline dummy query through the workflow so Uvicorn serves
    /health 200 only after models and graph singletons are resident in memory.
    """
    from evidenceflow.storage.embeddings import get_embedding, get_sparse_embedding, rerank_passages

    t0 = time.perf_counter()
    emb = get_embedding("EvidenceFlow ONNX dense warmup")
    sparse_idx, _sparse_vals = get_sparse_embedding("EvidenceFlow ONNX sparse warmup")
    reranked = rerank_passages(
        "Which setting controls sorting memory in PostgreSQL 16?",
        [
            {"chunk_id": "warmup-1", "content": "Parameter: work_mem (integer) sets memory for internal sort operations."},
            {"chunk_id": "warmup-2", "content": "Parameter: shared_buffers (integer) sets shared memory buffers."},
        ],
    )

    dummy_ok = False
    if run_dummy_query:
        from evidenceflow.graph.workflow import run_pipeline

        settings = get_settings()
        orig_key = settings.GEMINI_API_KEY
        try:
            # Force deterministic offline path during startup warm-up so zero live Gemini quota is spent
            settings.GEMINI_API_KEY = ""
            dummy_state = run_pipeline(
                query="Which setting controls sorting memory before writing to temporary files in PostgreSQL 16?",
                version="16",
                thread_id="bootstrap-warmup",
                use_postgres_checkpointer=False,
                enable_memory=False,
                enable_cache=False,
            )
            dummy_ok = not bool(getattr(dummy_state, "is_abstained", True))
        finally:
            settings.GEMINI_API_KEY = orig_key

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    info = {
        "dense_dim": len(emb),
        "sparse_nnz": len(sparse_idx),
        "reranked_count": len(reranked),
        "dummy_query_ran": bool(run_dummy_query),
        "dummy_query_answered": dummy_ok,
        "warmup_ms": elapsed_ms,
    }
    logger.info("Runtime ONNX warm-up complete: %s", info)
    return info


def main() -> None:
    configure_logging(
        level=os.getenv("LOG_LEVEL", "INFO"),
        log_format=os.getenv("LOG_FORMAT", "json"),
    )
    parser = argparse.ArgumentParser(description="Bootstrap EvidenceFlow dependencies and start API server.")
    parser.add_argument("--bootstrap-only", action="store_true", help="Run migrations/schema/indexing and exit")
    parser.add_argument("--skip-warmup", action="store_true", help="Skip ONNX model and dummy-query warm-up before serving")
    parser.add_argument("--host", default=os.getenv("API_HOST", "0.0.0.0"), help="Uvicorn bind host")
    parser.add_argument("--port", type=int, default=int(os.getenv("API_PORT", "8000")), help="Uvicorn bind port")
    args = parser.parse_args()

    bootstrap_dependencies()
    if args.bootstrap_only:
        return

    if not args.skip_warmup:
        warmup_runtime_models(run_dummy_query=True)

    # Import and run Uvicorn in-process (no os.execvp) so warmed ONNX models stay resident before /health returns 200
    import uvicorn
    from evidenceflow.api.app import app

    logger.info("Starting Uvicorn on %s:%d...", args.host, args.port)
    uvicorn.run(app, host=str(args.host), port=int(args.port))


if __name__ == "__main__":
    main()
