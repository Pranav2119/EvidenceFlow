"""
app.py: FastAPI application exposing EvidenceFlow AI over HTTP with:
  - GET /health (PostgreSQL, Qdrant, Neo4j, Redis readiness check)
  - POST /v1/query (API key authenticated + Redis per-user rate-limited query execution)
  - GET /v1/cache/stats (authenticated cache telemetry)
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException, Response, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from evidenceflow.api.auth import APIPrincipal, extract_bearer_or_api_key, verify_api_key
from evidenceflow.api.rate_limiter import RateLimitResult, RedisRateLimiter
from evidenceflow.cache.redis_stores import create_redis_client
from evidenceflow.config import get_settings
from evidenceflow.graph.nodes.cache_gatekeeper import get_cache_manager
from evidenceflow.graph.workflow import run_pipeline

logger = logging.getLogger(__name__)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000, description="User technical question")
    version: Optional[str] = Field(default=None, description="Optional PostgreSQL version scope (14, 15, 16)")
    thread_id: Optional[str] = Field(default=None, description="Optional conversation thread identifier")
    enable_memory: bool = Field(default=False, description="Enable Neo4j multi-turn conversational memory")
    enable_cache: bool = Field(default=True, description="Enable 5-layer Redis-backed ScopedCacheManager")
    use_postgres_checkpointer: bool = Field(default=False, description="Persist LangGraph state to Postgres checkpointer")


class CitationResponse(BaseModel):
    chunk_id: str
    doc_name: str
    section: str
    quote: str
    is_verified: bool
    chunk_hash: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    is_abstained: bool
    abstention_code: Optional[str] = None
    abstention_reason: Optional[str] = None
    target_version: Optional[str] = None
    prior_version: Optional[str] = None
    cache_hit: bool = False
    cached_layer: Optional[str] = None
    l1_passed: bool = False
    l2_invoked: bool = False
    l2_verdict: Optional[str] = None
    thread_id: str
    turn_id: Optional[str] = None
    citations: List[CitationResponse] = Field(default_factory=list)


def default_health_check() -> Dict[str, str]:
    """Probes PostgreSQL, Qdrant, Neo4j, and Redis connectivity."""
    settings = get_settings()
    checks: Dict[str, str] = {}

    # 1. PostgreSQL
    try:
        import psycopg
        from evidenceflow.storage.ledger import get_postgres_connection_string

        conn_str = get_postgres_connection_string(use_app_role=True)
        with psycopg.connect(conn_str, connect_timeout=2) as conn:
            conn.execute("SELECT 1;")
        checks["postgres"] = "ok"
    except Exception as exc:
        checks["postgres"] = f"error: {exc}"

    # 2. Qdrant
    try:
        from evidenceflow.storage import get_qdrant_client

        client = get_qdrant_client()
        client.get_collections()
        checks["qdrant"] = "ok"
    except Exception as exc:
        checks["qdrant"] = f"error: {exc}"

    # 3. Neo4j
    try:
        from evidenceflow.memory.connection import get_neo4j_session

        with get_neo4j_session() as session:
            session.run("RETURN 1").consume()
        checks["neo4j"] = "ok"
    except Exception as exc:
        checks["neo4j"] = f"error: {exc}"

    # 4. Redis
    try:
        r = create_redis_client(getattr(settings, "REDIS_URL", None), require_redis=True)
        if r is None:
            checks["redis"] = "error: unavailable"
        else:
            r.ping()
            checks["redis"] = "ok"
    except Exception as exc:
        checks["redis"] = f"error: {exc}"

    return checks


def _rate_limit_headers(res: RateLimitResult) -> Dict[str, str]:
    return {
        "X-RateLimit-Limit": str(res.limit),
        "X-RateLimit-Remaining": str(res.remaining),
        "X-RateLimit-Reset": str(res.reset_after_seconds),
    }


def create_app(
    *,
    rate_limiter: Optional[RedisRateLimiter] = None,
    pipeline_runner: Optional[Callable[..., Any]] = None,
    health_checker: Optional[Callable[[], Dict[str, str]]] = None,
    settings_provider: Optional[Callable[[], Any]] = None,
) -> FastAPI:
    """Builds the EvidenceFlow FastAPI application with injectable dependencies for clean testing."""
    app = FastAPI(
        title="EvidenceFlow AI API",
        version="0.2.0",
        description="Inspectable versioned RAG API with Redis cache, API key auth, and per-user rate limiting.",
    )

    _limiter_holder: Dict[str, Optional[RedisRateLimiter]] = {"instance": rate_limiter}
    run_fn = pipeline_runner or run_pipeline
    health_fn = health_checker or default_health_check
    cfg_fn = settings_provider or get_settings

    def _get_limiter() -> RedisRateLimiter:
        if _limiter_holder["instance"] is None:
            _limiter_holder["instance"] = RedisRateLimiter()
        return _limiter_holder["instance"]

    def _authenticate(
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
        authorization: Optional[str] = Header(default=None, alias="Authorization"),
    ) -> APIPrincipal:
        raw = extract_bearer_or_api_key(x_api_key=x_api_key, authorization=authorization)
        return verify_api_key(raw, settings=cfg_fn())

    def _authenticate_and_rate_limit(
        response: Response,
        principal: APIPrincipal = Depends(_authenticate),
    ) -> APIPrincipal:
        limiter = _get_limiter()
        rl = limiter.check(principal.user_id)
        headers = _rate_limit_headers(rl)
        for k, v in headers.items():
            response.headers[k] = v
        if not rl.allowed:
            headers["Retry-After"] = str(rl.reset_after_seconds)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded for user '{principal.user_id}'. Retry after {rl.reset_after_seconds}s.",
                headers=headers,
            )
        return principal

    @app.get("/health")
    def health() -> JSONResponse:
        checks = health_fn()
        all_ok = all(v == "ok" for v in checks.values())
        code = status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE
        return JSONResponse(
            status_code=code,
            content={"status": "ok" if all_ok else "degraded", "checks": checks},
        )

    @app.post("/v1/query", response_model=QueryResponse)
    def query_endpoint(
        payload: QueryRequest,
        principal: APIPrincipal = Depends(_authenticate_and_rate_limit),
    ) -> QueryResponse:
        thread_id = payload.thread_id or f"api-{principal.user_id}-{uuid.uuid4().hex[:8]}"
        state = run_fn(
            query=payload.query,
            version=payload.version,
            thread_id=thread_id,
            use_postgres_checkpointer=payload.use_postgres_checkpointer,
            enable_memory=payload.enable_memory,
            enable_cache=payload.enable_cache,
        )
        citations = [
            CitationResponse(
                chunk_id=c.chunk_id if hasattr(c, "chunk_id") else c["chunk_id"],
                doc_name=c.doc_name if hasattr(c, "doc_name") else c.get("doc_name", "unknown"),
                section=c.section if hasattr(c, "section") else c.get("section", "unknown"),
                quote=c.quote if hasattr(c, "quote") else c.get("quote", ""),
                is_verified=bool(c.is_verified if hasattr(c, "is_verified") else c.get("is_verified", False)),
                chunk_hash=c.chunk_hash if hasattr(c, "chunk_hash") else c.get("chunk_hash"),
            )
            for c in (state.citations or [])
        ]
        return QueryResponse(
            answer=state.draft_answer,
            is_abstained=bool(state.is_abstained),
            abstention_code=state.abstention_code,
            abstention_reason=state.abstention_reason,
            target_version=state.target_version,
            prior_version=state.prior_version,
            cache_hit=bool(state.cache_hit),
            cached_layer=state.cached_layer,
            l1_passed=bool(state.l1_passed),
            l2_invoked=bool(state.l2_invoked),
            l2_verdict=state.l2_verdict,
            thread_id=state.thread_id,
            turn_id=state.turn_id,
            citations=citations,
        )

    @app.get("/v1/cache/stats")
    def cache_stats(
        _principal: APIPrincipal = Depends(_authenticate_and_rate_limit),
    ) -> Dict[str, Any]:
        return get_cache_manager().get_stats()

    return app


app = create_app()
