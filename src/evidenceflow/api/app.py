"""
app.py: FastAPI application exposing EvidenceFlow AI over HTTP with:
  - GET /health (PostgreSQL, Qdrant, Neo4j, Redis readiness check without leaking internals)
  - POST /v1/query (API key auth, Redis hashed-key rate limiting, per-user thread isolation)
  - GET /v1/cache/stats (authenticated cache telemetry)
  - Global exception handler preventing stack traces in HTTP responses
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response, status
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field, field_validator

from evidenceflow.api.auth import (
    APIPrincipal,
    extract_bearer_or_api_key,
    hash_api_key,
    validate_api_startup_security,
    verify_api_key,
)
from evidenceflow.api.rate_limiter import RateLimitResult, RateLimiterUnavailableError, RedisRateLimiter
from evidenceflow.cache.redis_stores import create_redis_client
from evidenceflow.config import get_settings
from evidenceflow.graph.nodes.cache_gatekeeper import get_cache_manager
from evidenceflow.graph.workflow import run_pipeline
from evidenceflow.observability.logging import configure_logging, get_request_id, reset_log_context, set_log_context
from evidenceflow.observability.metrics import PricingSchedule
from evidenceflow.observability.monitoring import (
    AlertDispatcher,
    DailyBudgetExceededError,
    DailyBudgetTracker,
    DailyGeminiCallCapExceededError,
    DailyGeminiCallCapTracker,
    DailyLiveQueryCapExceededError,
    DailyLiveQueryCapTracker,
    ObservabilityRegistry,
    get_model_pricing,
    set_global_alert_hook,
)

logger = logging.getLogger(__name__)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000, description="User technical question")
    version: Optional[str] = Field(default=None, description="Optional PostgreSQL version scope (14, 15, 16)")
    thread_id: Optional[str] = Field(default=None, max_length=128, description="Optional conversation thread identifier")
    enable_memory: bool = Field(default=False, description="Enable Neo4j multi-turn conversational memory")
    enable_cache: bool = Field(default=True, description="Enable 5-layer Redis-backed ScopedCacheManager")
    use_postgres_checkpointer: bool = Field(default=False, description="Persist LangGraph state to Postgres checkpointer")

    @field_validator("query")
    @classmethod
    def _validate_non_blank_query(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Query must not be empty or whitespace-only.")
        return stripped


class CacheProbeRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000, description="User technical question to probe in cache")
    version: Optional[str] = Field(default=None, description="Optional PostgreSQL version scope (14, 15, 16)")

    @field_validator("query")
    @classmethod
    def _validate_non_blank_probe_query(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Query must not be empty or whitespace-only.")
        return stripped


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
    latency_ms: float = 0.0
    estimated_cost_usd: Optional[float] = None
    synthesis_mode: Optional[str] = None
    circuit_breaker_open: bool = False
    citations: List[CitationResponse] = Field(default_factory=list)


_UNSET = object()


class ThreadOwnershipStore:
    """Binds thread_id -> user_id in dedicated non-evicting Redis with TTL; fails closed if unavailable."""

    def __init__(
        self,
        redis_client: Any = _UNSET,
        prefix: str = "evidenceflow:thread_owner",
        ttl_seconds: Optional[int] = None,
    ) -> None:
        settings = get_settings()
        if redis_client is _UNSET:
            if getattr(settings, "REDIS_ENABLED", True):
                sec_url = getattr(settings, "REDIS_SECURITY_URL", None) or getattr(settings, "REDIS_URL", None)
                self._redis = create_redis_client(sec_url, require_redis=False)
            else:
                self._redis = None
        else:
            self._redis = redis_client
        self._prefix = prefix
        default_ttl = int(getattr(settings, "THREAD_OWNERSHIP_TTL_SECONDS", 604800))
        self.ttl_seconds = max(60, int(ttl_seconds if ttl_seconds is not None else default_ttl))

    def verify_or_bind(self, thread_id: str, user_id: str) -> None:
        clean_tid = thread_id.strip()
        clean_uid = user_id.strip()
        if not clean_tid or not clean_uid:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid thread_id or principal.")

        if self._redis is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Thread isolation backend unavailable.",
            )

        rkey = f"{self._prefix}:{clean_tid}"
        try:
            was_set = bool(self._redis.set(rkey, clean_uid, nx=True, ex=self.ttl_seconds))
            if was_set:
                return
            owner = self._redis.get(rkey)
            if owner and str(owner) != clean_uid:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Access denied: thread belongs to another user.",
                )
            if not owner:
                # Key expired between SET NX and GET; bind cleanly with TTL
                self._redis.set(rkey, clean_uid, ex=self.ttl_seconds)
            else:
                self._redis.expire(rkey, self.ttl_seconds)
            return
        except HTTPException:
            raise
        except Exception as exc:
            logger.warning("Redis thread ownership check failed (%s); refusing request.", exc)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Thread isolation backend unavailable.",
            ) from exc


def default_health_check() -> Dict[str, str]:
    """Probes PostgreSQL, Qdrant, Neo4j, and Redis connectivity without exposing error strings."""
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
        logger.warning("Health check failed for postgres: %s", exc)
        checks["postgres"] = "unavailable"

    # 2. Qdrant
    try:
        from evidenceflow.storage import get_qdrant_client

        client = get_qdrant_client()
        client.get_collections()
        checks["qdrant"] = "ok"
    except Exception as exc:
        logger.warning("Health check failed for qdrant: %s", exc)
        checks["qdrant"] = "unavailable"

    # 3. Neo4j
    try:
        from evidenceflow.memory.connection import get_neo4j_session

        with get_neo4j_session() as session:
            session.run("RETURN 1").consume()
        checks["neo4j"] = "ok"
    except Exception as exc:
        logger.warning("Health check failed for neo4j: %s", exc)
        checks["neo4j"] = "unavailable"

    # 4. Redis (Cache & Security)
    try:
        r = create_redis_client(getattr(settings, "REDIS_URL", None), require_redis=True)
        if r is None:
            checks["redis"] = "unavailable"
        else:
            r.ping()
            checks["redis"] = "ok"
    except Exception as exc:
        logger.warning("Health check failed for redis: %s", exc)
        checks["redis"] = "unavailable"

    try:
        sec_url = getattr(settings, "REDIS_SECURITY_URL", None) or getattr(settings, "REDIS_URL", None)
        r_sec = create_redis_client(sec_url, require_redis=True)
        if r_sec is None:
            checks["redis_security"] = "unavailable"
        else:
            r_sec.ping()
            checks["redis_security"] = "ok"
    except Exception as exc:
        logger.warning("Health check failed for redis_security: %s", exc)
        checks["redis_security"] = "unavailable"

    return checks


def _rate_limit_headers(res: RateLimitResult) -> Dict[str, str]:
    return {
        "X-RateLimit-Limit": str(res.limit),
        "X-RateLimit-Remaining": str(res.remaining),
        "X-RateLimit-Reset": str(res.reset_after_seconds),
    }


def _default_cache_hit_probe(query: str, version: Optional[str]) -> bool:
    """Checks deterministically (zero LLM calls) whether a query has a valid cached answer."""
    from evidenceflow.cache.validator import validate_cache_hit
    from evidenceflow.graph.nodes.cache_gatekeeper import get_cache_manager, get_corpus_database
    from evidenceflow.graph.nodes.planner import extract_versions
    from evidenceflow.guardrails.input_guardrail import evaluate_input_guardrails

    passed, _code, _reason = evaluate_input_guardrails(query)
    if not passed:
        return False
    target_ver, _ = extract_versions(query, version)
    cm = get_cache_manager()
    lookup = cm.lookup(query=query, target_versions=target_ver)
    if not lookup.hit or not lookup.answer:
        return False
    is_valid, _reason, _stale = validate_cache_hit(
        cached_citations=lookup.citations,
        db=get_corpus_database(),
        current_config_version=cm.default_config_version,
        current_guardrail_version=cm.default_guardrail_version,
    )
    return bool(is_valid)


def create_app(
    *,
    rate_limiter: Optional[RedisRateLimiter] = None,
    pipeline_runner: Optional[Callable[..., Any]] = None,
    health_checker: Optional[Callable[[], Dict[str, str]]] = None,
    settings_provider: Optional[Callable[[], Any]] = None,
    thread_store: Optional[ThreadOwnershipStore] = None,
    budget_tracker: Optional[DailyBudgetTracker] = None,
    demo_query_cap_tracker: Optional[DailyLiveQueryCapTracker] = None,
    demo_gemini_call_cap_tracker: Optional[DailyGeminiCallCapTracker] = None,
    cache_hit_probe: Optional[Callable[[str, Optional[str]], bool]] = None,
    alert_dispatcher: Optional[AlertDispatcher] = None,
    metrics_registry: Optional[ObservabilityRegistry] = None,
) -> FastAPI:
    """Builds the EvidenceFlow FastAPI application with injectable dependencies for clean testing."""
    cfg_fn = settings_provider or get_settings
    startup_cfg = cfg_fn()
    configure_logging(
        level=getattr(startup_cfg, "LOG_LEVEL", "INFO"),
        log_format=getattr(startup_cfg, "LOG_FORMAT", "json"),
    )
    validate_api_startup_security(startup_cfg)

    env_val = str(getattr(startup_cfg, "APP_ENV", os.getenv("APP_ENV", "development")) or "").strip().lower()
    is_prod = env_val in {"production", "prod"}

    app = FastAPI(
        title="EvidenceFlow AI API",
        version="0.2.0",
        description="Inspectable versioned RAG API with Redis cache, API key auth, and per-user rate limiting.",
        docs_url=None if is_prod else "/docs",
        redoc_url=None if is_prod else "/redoc",
        openapi_url=None if is_prod else "/openapi.json",
    )

    _limiter_holder: Dict[str, Optional[RedisRateLimiter]] = {"instance": rate_limiter}
    _thread_holder: Dict[str, Optional[ThreadOwnershipStore]] = {"instance": thread_store}
    _budget_holder: Dict[str, Optional[DailyBudgetTracker]] = {"instance": budget_tracker}
    _demo_cap_holder: Dict[str, Optional[DailyLiveQueryCapTracker]] = {"instance": demo_query_cap_tracker}
    _demo_gemini_cap_holder: Dict[str, Optional[DailyGeminiCallCapTracker]] = {
        "instance": demo_gemini_call_cap_tracker
    }
    _alert_holder: Dict[str, Optional[AlertDispatcher]] = {"instance": alert_dispatcher}
    _metrics_reg = metrics_registry or ObservabilityRegistry()
    run_fn = pipeline_runner or run_pipeline
    health_fn = health_checker or default_health_check
    probe_cache_fn = cache_hit_probe or _default_cache_hit_probe

    def _get_alerter() -> AlertDispatcher:
        if _alert_holder["instance"] is None:
            cfg = cfg_fn()
            _alert_holder["instance"] = AlertDispatcher(
                webhook_url=str(getattr(cfg, "ALERT_WEBHOOK_URL", "") or ""),
                sentry_dsn=str(getattr(cfg, "SENTRY_DSN", "") or ""),
                environment=str(getattr(cfg, "APP_ENV", "development") or "development"),
                cooldown_seconds=float(getattr(cfg, "ALERT_COOLDOWN_SECONDS", 300) or 0.0),
            )
        return _alert_holder["instance"]

    set_global_alert_hook(_get_alerter(), _metrics_reg)

    def _get_budget_tracker() -> DailyBudgetTracker:
        if _budget_holder["instance"] is None:
            cfg = cfg_fn()
            sec_client = None
            if getattr(cfg, "REDIS_ENABLED", True):
                sec_url = getattr(cfg, "REDIS_SECURITY_URL", None) or getattr(cfg, "REDIS_URL", None)
                sec_client = create_redis_client(sec_url, require_redis=False)
            limit = float(getattr(cfg, "DAILY_LLM_BUDGET_USD", 5.0) or 0.0)
            _budget_holder["instance"] = DailyBudgetTracker(limit_usd=limit, redis_client=sec_client)
        return _budget_holder["instance"]

    def _get_demo_cap_tracker() -> Optional[DailyLiveQueryCapTracker]:
        if _demo_cap_holder["instance"] is not None:
            return _demo_cap_holder["instance"]
        cfg = cfg_fn()
        if not bool(getattr(cfg, "DEMO_MODE", False)):
            return None
        cap = int(getattr(cfg, "DEMO_DAILY_QUERY_CAP", 150) or 0)
        if cap <= 0:
            return None
        sec_client = None
        if getattr(cfg, "REDIS_ENABLED", True):
            sec_url = getattr(cfg, "REDIS_SECURITY_URL", None) or getattr(cfg, "REDIS_URL", None)
            sec_client = create_redis_client(sec_url, require_redis=False)
        _demo_cap_holder["instance"] = DailyLiveQueryCapTracker(cap=cap, redis_client=sec_client)
        return _demo_cap_holder["instance"]

    def _get_demo_gemini_cap_tracker() -> Optional[DailyGeminiCallCapTracker]:
        if _demo_gemini_cap_holder["instance"] is not None:
            return _demo_gemini_cap_holder["instance"]
        cfg = cfg_fn()
        if not bool(getattr(cfg, "DEMO_MODE", False)):
            return None
        cap = int(getattr(cfg, "DEMO_DAILY_GEMINI_CALL_CAP", 200) or 0)
        if cap <= 0:
            return None
        sec_client = None
        if getattr(cfg, "REDIS_ENABLED", True):
            sec_url = getattr(cfg, "REDIS_SECURITY_URL", None) or getattr(cfg, "REDIS_URL", None)
            sec_client = create_redis_client(sec_url, require_redis=False)
        _demo_gemini_cap_holder["instance"] = DailyGeminiCallCapTracker(cap=cap, redis_client=sec_client)
        return _demo_gemini_cap_holder["instance"]

    def _current_pricing() -> PricingSchedule:
        cfg = cfg_fn()
        model_name = str(getattr(cfg, "GEMINI_MODEL", "gemini-3.5-flash-lite") or "gemini-3.5-flash-lite")
        return get_model_pricing(
            model_name,
            input_override=getattr(cfg, "GEMINI_INPUT_USD_PER_1M", None),
            output_override=getattr(cfg, "GEMINI_OUTPUT_USD_PER_1M", None),
        )

    @app.middleware("http")
    async def _request_context_middleware(request: Request, call_next: Callable[..., Any]) -> Response:
        req_id = (request.headers.get("X-Request-ID") or "").strip() or uuid.uuid4().hex
        tokens = set_log_context(request_id=req_id)
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            if request.url.path != "/metrics":
                logger.info(
                    "HTTP request completed",
                    extra={
                        "method": request.method,
                        "path": request.url.path,
                        "status_code": response.status_code,
                        "latency_ms": elapsed_ms,
                    },
                )
            return response
        finally:
            reset_log_context(tokens)

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        req_id = get_request_id() or uuid.uuid4().hex
        route = request.scope.get("route")
        safe_endpoint = str(getattr(route, "path", "/unmatched"))
        logger.exception(
            "Unhandled API exception",
            extra={
                "request_id": req_id,
                "method": request.method,
                "path": safe_endpoint,
                "error_type": type(exc).__name__,
            },
        )
        _metrics_reg.record_non_pipeline_request(
            endpoint=safe_endpoint,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            outcome="error",
        )
        alerter = _get_alerter()
        if alerter.is_configured():
            res = alerter.send_alert(
                event="unhandled_exception",
                severity="error",
                message=f"Unhandled {type(exc).__name__} on {request.method} {safe_endpoint}",
                details={"request_id": req_id, "path": safe_endpoint, "error_type": type(exc).__name__},
            )
            if res.get("webhook_sent") or res.get("sentry_sent"):
                _metrics_reg.record_alert("unhandled_exception")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error"},
            headers={"X-Request-ID": req_id},
        )

    def _get_limiter() -> RedisRateLimiter:
        if _limiter_holder["instance"] is None:
            _limiter_holder["instance"] = RedisRateLimiter()
        return _limiter_holder["instance"]

    def _get_thread_store() -> ThreadOwnershipStore:
        if _thread_holder["instance"] is None:
            settings = cfg_fn()
            redis_client = None
            if getattr(settings, "REDIS_ENABLED", True):
                sec_url = getattr(settings, "REDIS_SECURITY_URL", None) or getattr(settings, "REDIS_URL", None)
                redis_client = create_redis_client(sec_url, require_redis=False)
            ttl_val = getattr(settings, "THREAD_OWNERSHIP_TTL_SECONDS", 604800)
            _thread_holder["instance"] = ThreadOwnershipStore(redis_client=redis_client, ttl_seconds=ttl_val)
        return _thread_holder["instance"]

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
        rl_subject = principal.api_key_hash or hash_api_key(principal.user_id)
        try:
            rl = limiter.check(rl_subject)
        except RateLimiterUnavailableError:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Rate limiting service unavailable",
            )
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
        raw_checks = health_fn()
        sanitized_checks = {
            str(k): ("ok" if str(v).lower() == "ok" else "unavailable")
            for k, v in raw_checks.items()
        }
        all_ok = bool(sanitized_checks) and all(v == "ok" for v in sanitized_checks.values())
        if not all_ok:
            failed = sorted(k for k, v in sanitized_checks.items() if v != "ok")
            alerter = _get_alerter()
            if alerter.is_configured():
                res = alerter.send_alert(
                    event="health_degraded",
                    severity="error",
                    message=f"Readiness health check degraded (failed={','.join(failed) or 'none'})",
                    details={"failed_checks": failed, "checks": sanitized_checks},
                )
                if res.get("webhook_sent") or res.get("sentry_sent"):
                    _metrics_reg.record_alert("health_degraded")
        code = status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE
        return JSONResponse(
            status_code=code,
            content={"status": "ok" if all_ok else "degraded", "checks": sanitized_checks},
        )

    @app.get("/metrics")
    def metrics_endpoint(
        format: Optional[str] = Query(default=None),
        _principal: APIPrincipal = Depends(_authenticate),
    ) -> Response:
        tracker = _get_budget_tracker()
        daily_spend = tracker.get_daily_spend()
        if (format or "").strip().lower() == "json":
            return JSONResponse(
                content=_metrics_reg.snapshot(
                    daily_spend_usd=daily_spend,
                    daily_budget_usd=tracker.limit_usd,
                )
            )
        prom_text = _metrics_reg.render_prometheus(
            daily_spend_usd=daily_spend,
            daily_budget_usd=tracker.limit_usd,
        )
        return PlainTextResponse(content=prom_text, media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.post("/v1/query", response_model=QueryResponse)
    def query_endpoint(
        payload: QueryRequest,
        response: Response,
        principal: APIPrincipal = Depends(_authenticate_and_rate_limit),
    ) -> QueryResponse:
        t_start = time.perf_counter()
        thread_id = (payload.thread_id or "").strip() or f"api-{principal.user_id}-{uuid.uuid4().hex[:8]}"
        _get_thread_store().verify_or_bind(thread_id, principal.user_id)

        is_cached_hit: Optional[bool] = None

        def _check_cached_hit() -> bool:
            nonlocal is_cached_hit
            if is_cached_hit is None:
                is_cached_hit = bool(payload.enable_cache) and bool(probe_cache_fn(payload.query, payload.version))
            return is_cached_hit

        tracker = _get_budget_tracker()
        try:
            tracker.check_budget()
        except DailyBudgetExceededError as exc:
            if not _check_cached_hit():
                _metrics_reg.record_non_pipeline_request(
                    endpoint="/v1/query",
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    outcome="budget_exceeded",
                )
                alerter = _get_alerter()
                if alerter.is_configured():
                    res = alerter.send_alert(
                        event="budget_exceeded",
                        severity="warning",
                        message=str(exc),
                        details={"spent_usd": exc.spent_usd, "limit_usd": exc.limit_usd, "user_id": principal.user_id},
                    )
                    if res.get("webhook_sent") or res.get("sentry_sent"):
                        _metrics_reg.record_alert("budget_exceeded")
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=str(exc),
                )

        demo_cap = _get_demo_cap_tracker()
        if demo_cap is not None:
            try:
                demo_cap.check_cap()
            except DailyLiveQueryCapExceededError as exc:
                if not _check_cached_hit():
                    _metrics_reg.record_non_pipeline_request(
                        endpoint="/v1/query",
                        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                        outcome="demo_daily_cap_exceeded",
                    )
                    raise HTTPException(
                        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                        detail=str(exc),
                    )

        demo_gemini_cap = _get_demo_gemini_cap_tracker()
        if demo_gemini_cap is not None:
            try:
                demo_gemini_cap.check_cap()
            except DailyGeminiCallCapExceededError as exc:
                if not _check_cached_hit():
                    _metrics_reg.record_non_pipeline_request(
                        endpoint="/v1/query",
                        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                        outcome="demo_gemini_call_cap_exceeded",
                    )
                    raise HTTPException(
                        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                        detail=str(exc),
                    )

        state = run_fn(
            query=payload.query,
            version=payload.version,
            thread_id=thread_id,
            use_postgres_checkpointer=payload.use_postgres_checkpointer,
            enable_memory=payload.enable_memory,
            enable_cache=payload.enable_cache,
        )
        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        audit_trail = list(getattr(state, "audit_trail", []) or [])
        is_abstained = bool(state.is_abstained)
        cache_hit = bool(state.cache_hit)
        outcome = "cache_hit" if cache_hit else ("abstained" if is_abstained else "answered")

        obs = _metrics_reg.record_query_observability(
            endpoint="/v1/query",
            status_code=status.HTTP_200_OK,
            outcome=outcome,
            latency_ms=elapsed_ms,
            audit_trail=audit_trail,
            cache_hit=cache_hit,
            is_abstained=is_abstained,
            pricing=_current_pricing(),
            trace_id=str(getattr(state, "turn_id", None) or get_request_id() or "trace"),
        )
        req_cost = float(obs["request_cost_usd"])
        if req_cost > 0.0:
            tracker.record_spend(req_cost)

        response.headers["X-Request-Latency-Ms"] = f"{elapsed_ms:.3f}"
        response.headers["X-Request-Cost-USD"] = f"{req_cost:.8f}"

        logger.info(
            "Query processed",
            extra={
                "thread_id": state.thread_id,
                "turn_id": state.turn_id,
                "outcome": outcome,
                "cache_hit": cache_hit,
                "is_abstained": is_abstained,
                "target_version": state.target_version,
                "latency_ms": elapsed_ms,
                "cost_usd": req_cost,
            },
        )

        aw_entry = next(
            (a for a in reversed(audit_trail) if isinstance(a, dict) and a.get("node") == "answer_writer"),
            {},
        )
        synth_mode = getattr(state, "synthesis_mode", None) or aw_entry.get("synthesis_mode")
        cb_open = bool(aw_entry.get("circuit_breaker_open", False) or aw_entry.get("llm_status") == "circuit_open")

        if not cache_hit:
            gemini_calls_made = sum(
                max(1, int(step.get("gemini_attempts") or (1 + int(step.get("retry_count") or 0))))
                for step in audit_trail
                if isinstance(step, dict) and step.get("usage_source") in {"provider", "unknown"}
            )
            used_live_llm = gemini_calls_made > 0 or str(synth_mode or "").lower() == "llm"
            if demo_cap is not None and used_live_llm:
                demo_cap.increment()
            if demo_gemini_cap is not None and used_live_llm:
                demo_gemini_cap.increment(max(1, gemini_calls_made))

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
            is_abstained=is_abstained,
            abstention_code=state.abstention_code,
            abstention_reason=state.abstention_reason,
            target_version=state.target_version,
            prior_version=state.prior_version,
            cache_hit=cache_hit,
            cached_layer=state.cached_layer,
            l1_passed=bool(state.l1_passed),
            l2_invoked=bool(state.l2_invoked),
            l2_verdict=state.l2_verdict,
            thread_id=state.thread_id,
            turn_id=state.turn_id,
            latency_ms=elapsed_ms,
            estimated_cost_usd=req_cost,
            synthesis_mode=synth_mode,
            circuit_breaker_open=cb_open,
            citations=citations,
        )

    @app.post("/v1/cache/probe")
    def cache_probe(
        payload: CacheProbeRequest,
        _principal: APIPrincipal = Depends(_authenticate_and_rate_limit),
    ) -> Dict[str, bool]:
        return {"cached": bool(probe_cache_fn(payload.query, payload.version))}

    @app.get("/v1/cache/stats")
    def cache_stats(
        _principal: APIPrincipal = Depends(_authenticate_and_rate_limit),
    ) -> Dict[str, Any]:
        return get_cache_manager().get_stats()

    return app


app = create_app()
