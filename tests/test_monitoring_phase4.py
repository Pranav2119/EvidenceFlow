"""
test_monitoring_phase4.py: Tests for Phase 4 monitoring:
  - Structured JSON logging with context correlation & secret redaction
  - /metrics endpoint (Prometheus exposition & JSON)
  - Live per-request cost and latency via metrics.py helpers
  - Daily LLM budget cap backed by Redis
  - Webhook and Sentry error alerting
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
import uuid

from fastapi.testclient import TestClient
import pytest

from evidenceflow.api.app import ThreadOwnershipStore, create_app
from evidenceflow.api.rate_limiter import RedisRateLimiter
from evidenceflow.cache.manager import ScopedCacheManager
from evidenceflow.cache.models import CachedCitation
from evidenceflow.cache.redis_stores import create_redis_client
from evidenceflow.cache.validator import InMemoryCorpusDatabase
from evidenceflow.config import Settings, get_settings
from evidenceflow.graph.nodes.cache_gatekeeper import (
    cache_gatekeeper_node,
    get_cache_manager,
    get_corpus_database,
    set_cache_manager,
    set_corpus_database,
)
from evidenceflow.llm_resilience import CircuitBreaker, invoke_gemini_with_resilience
from evidenceflow.observability.logging import (
    StructuredJsonFormatter,
    format_query_for_log,
    reset_log_context,
    set_log_context,
)
from evidenceflow.observability.monitoring import (
    AlertDispatcher,
    DailyBudgetTracker,
    ObservabilityRegistry,
    get_model_pricing,
)
from evidenceflow.state import EvidenceFlowState


def _dev_cfg(**overrides):
    base = {
        "API_KEY": "phase4-monitoring-test-key-1234",
        "API_KEYS_JSON": "",
        "APP_ENV": "development",
        "REDIS_ENABLED": True,
        "LOG_LEVEL": "INFO",
        "LOG_FORMAT": "json",
        "DAILY_LLM_BUDGET_USD": 5.0,
        "GEMINI_MODEL": "gemini-2.5-flash",
        "GEMINI_INPUT_USD_PER_1M": 0.10,
        "GEMINI_OUTPUT_USD_PER_1M": 0.40,
        "ALERT_WEBHOOK_URL": "",
        "SENTRY_DSN": "",
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_structured_json_logging_formats_and_redacts_secrets():
    formatter = StructuredJsonFormatter()
    tokens = set_log_context(request_id="req-abc-123", thread_id="thr-xyz-9")
    try:
        record = logging.LogRecord(
            name="evidenceflow.api.app",
            level=logging.INFO,
            pathname=__file__,
            lineno=10,
            msg="Call failed with AIzaSySecretGoogleApiKey1234567890 and Bearer super_secret_token",
            args=(),
            exc_info=None,
        )
        record.api_key = "raw-api-key-value"
        record.password = "super-secret-password"
        record.latency_ms = 42.5
        record.cost_usd = 0.0003

        rendered = formatter.format(record)
    finally:
        reset_log_context(tokens)

    parsed = json.loads(rendered)
    assert parsed["level"] == "INFO"
    assert parsed["request_id"] == "req-abc-123"
    assert parsed["thread_id"] == "thr-xyz-9"
    assert parsed["latency_ms"] == 42.5
    assert parsed["cost_usd"] == 0.0003
    assert parsed["api_key"] == "[REDACTED]"
    assert parsed["password"] == "[REDACTED]"
    assert "AIzaSySecretGoogleApiKey" not in parsed["message"]
    assert "super_secret_token" not in parsed["message"]


def test_live_per_request_cost_latency_and_metrics_endpoint():
    settings = get_settings()
    sec_client = create_redis_client(settings.REDIS_SECURITY_URL, require_redis=True)
    prefix = f"evidenceflow:test:p4metrics:{uuid.uuid4().hex[:8]}"
    cfg = _dev_cfg()

    def runner(**kw):
        if "cached" in kw["query"].lower():
            return EvidenceFlowState(
                query=kw["query"],
                thread_id=kw["thread_id"],
                turn_id="turn-cache-1",
                target_version="16",
                draft_answer="Cached answer [^pg16-c1].",
                cache_hit=True,
                cached_layer="L1_EXACT",
                l1_passed=True,
                audit_trail=[
                    {"node": "input_guardrail", "action": "passed", "latency_ms": 0.2},
                    {"node": "cache_gatekeeper", "action": "cache_hit", "cache_hit": True, "latency_ms": 9.5},
                ],
            )
        return EvidenceFlowState(
            query=kw["query"],
            thread_id=kw["thread_id"],
            turn_id="turn-llm-1",
            target_version="16",
            draft_answer="The default is 128MB [^pg16-c1].",
            cache_hit=False,
            l1_passed=True,
            audit_trail=[
                {"node": "input_guardrail", "action": "passed", "latency_ms": 0.3},
                {"node": "retriever", "action": "retrieved", "latency_ms": 25.0},
                {
                    "node": "answer_writer",
                    "action": "generated",
                    "provider": "google",
                    "model": "gemini-2.5-flash",
                    "usage_source": "provider",
                    "prompt_tokens": 1000,
                    "candidate_tokens": 500,
                    "llm_status": "ok",
                    "latency_ms": 120.0,
                },
            ],
        )

    reg = ObservabilityRegistry()
    budget = DailyBudgetTracker(limit_usd=5.0, redis_client=sec_client, prefix=f"{prefix}:budget")
    app = create_app(
        rate_limiter=RedisRateLimiter(redis_client=sec_client, limit=20, window_seconds=60, prefix=f"{prefix}:rl"),
        thread_store=ThreadOwnershipStore(redis_client=sec_client, prefix=f"{prefix}:owner"),
        pipeline_runner=runner,
        settings_provider=lambda: cfg,
        budget_tracker=budget,
        metrics_registry=reg,
    )
    client = TestClient(app)
    try:
        r1 = client.post(
            "/v1/query",
            json={"query": "What is shared_buffers?"},
            headers={"X-API-Key": cfg.API_KEY, "X-Request-ID": "req-p4-1"},
        )
        assert r1.status_code == 200
        assert r1.headers["X-Request-ID"] == "req-p4-1"
        assert float(r1.headers["X-Request-Latency-Ms"]) >= 0.0
        # 1000 * $0.10/1M + 500 * $0.40/1M = 0.0001 + 0.0002 = 0.0003 USD
        assert r1.json()["estimated_cost_usd"] == pytest.approx(0.0003, rel=1e-6)
        assert float(r1.headers["X-Request-Cost-USD"]) == pytest.approx(0.0003, rel=1e-6)

        r2 = client.post(
            "/v1/query",
            json={"query": "What is cached shared_buffers?"},
            headers={"X-API-Key": cfg.API_KEY},
        )
        assert r2.status_code == 200
        assert r2.json()["estimated_cost_usd"] == 0.0

        prom = client.get("/metrics", headers={"X-API-Key": cfg.API_KEY})
        assert prom.status_code == 200
        assert "text/plain" in prom.headers["content-type"]
        body = prom.text
        assert 'evidenceflow_requests_total{endpoint="/v1/query",status_code="200",outcome="answered"} 1' in body
        assert 'evidenceflow_requests_total{endpoint="/v1/query",status_code="200",outcome="cache_hit"} 1' in body
        assert "evidenceflow_cache_hits_total 1" in body
        assert "evidenceflow_cache_misses_total 1" in body
        assert "evidenceflow_llm_cost_usd_total 0.00030000" in body
        assert 'evidenceflow_llm_tokens_total{type="input"} 1000' in body
        assert 'evidenceflow_llm_tokens_total{type="output"} 500' in body

        jm = client.get("/metrics?format=json", headers={"X-API-Key": cfg.API_KEY})
        assert jm.status_code == 200
        jdata = jm.json()
        assert jdata["daily_llm_spend_usd"] == pytest.approx(0.0003, rel=1e-6)
        assert "answer_writer" in jdata["stage_latency_ms"]
    finally:
        for k in list(sec_client.scan_iter(match=f"{prefix}:*")):
            sec_client.delete(k)


def test_daily_budget_cap_enforced_in_redis_and_triggers_alert():
    settings = get_settings()
    sec_client = create_redis_client(settings.REDIS_SECURITY_URL, require_redis=True)
    prefix = f"evidenceflow:test:p4budget:{uuid.uuid4().hex[:8]}"
    cfg = _dev_cfg(DAILY_LLM_BUDGET_USD=0.0005, ALERT_WEBHOOK_URL="https://hooks.example.test/alert")

    sent_alerts = []

    def fake_post(url, **kwargs):
        sent_alerts.append((url, kwargs))
        return SimpleNamespace(status_code=200)

    def expensive_runner(**kw):
        return EvidenceFlowState(
            query=kw["query"],
            thread_id=kw["thread_id"],
            draft_answer="Expensive answer [^pg16-c1].",
            l1_passed=True,
            audit_trail=[
                {
                    "node": "answer_writer",
                    "usage_source": "provider",
                    "model": "gemini-2.5-flash",
                    "prompt_tokens": 2000,
                    "candidate_tokens": 1000,  # $0.0002 + $0.0004 = $0.0006 > $0.0005 cap
                    "llm_status": "ok",
                    "latency_ms": 50.0,
                }
            ],
        )

    budget = DailyBudgetTracker(limit_usd=0.0005, redis_client=sec_client, prefix=f"{prefix}:budget")
    alerter = AlertDispatcher(webhook_url="https://hooks.example.test/alert", http_post=fake_post)
    reg = ObservabilityRegistry()
    app = create_app(
        rate_limiter=RedisRateLimiter(redis_client=sec_client, limit=20, window_seconds=60, prefix=f"{prefix}:rl"),
        thread_store=ThreadOwnershipStore(redis_client=sec_client, prefix=f"{prefix}:owner"),
        pipeline_runner=expensive_runner,
        settings_provider=lambda: cfg,
        budget_tracker=budget,
        alert_dispatcher=alerter,
        metrics_registry=reg,
    )
    client = TestClient(app)
    try:
        first = client.post("/v1/query", json={"query": "What is work_mem?"}, headers={"X-API-Key": cfg.API_KEY})
        assert first.status_code == 200
        assert budget.get_daily_spend() == pytest.approx(0.0006, rel=1e-6)

        second = client.post("/v1/query", json={"query": "What is shared_buffers?"}, headers={"X-API-Key": cfg.API_KEY})
        assert second.status_code == 429
        assert "Daily LLM budget cap exceeded" in second.json()["detail"]
        assert len(sent_alerts) == 1
        assert sent_alerts[0][1]["json"]["event"] == "budget_exceeded"
        assert "evidenceflow_alerts_sent_total{event=\"budget_exceeded\"} 1" in client.get(
            "/metrics", headers={"X-API-Key": cfg.API_KEY}
        ).text
    finally:
        for k in list(sec_client.scan_iter(match=f"{prefix}:*")):
            sec_client.delete(k)


def test_error_alerts_webhook_and_sentry_on_unhandled_exception():
    settings = get_settings()
    sec_client = create_redis_client(settings.REDIS_SECURITY_URL, require_redis=True)
    prefix = f"evidenceflow:test:p4alert:{uuid.uuid4().hex[:8]}"
    cfg = _dev_cfg()

    captured_calls = []

    def fake_post(url, **kwargs):
        captured_calls.append((url, kwargs))
        return SimpleNamespace(status_code=200)

    def crashing_runner(**_kw):
        raise RuntimeError("Simulated database crash")

    alerter = AlertDispatcher(
        webhook_url="https://hooks.example.test/errors",
        sentry_dsn="https://pubkey123@o0.ingest.sentry.io/42",
        environment="production",
        http_post=fake_post,
    )
    reg = ObservabilityRegistry()
    app = create_app(
        rate_limiter=RedisRateLimiter(redis_client=sec_client, limit=20, window_seconds=60, prefix=f"{prefix}:rl"),
        thread_store=ThreadOwnershipStore(redis_client=sec_client, prefix=f"{prefix}:owner"),
        pipeline_runner=crashing_runner,
        settings_provider=lambda: cfg,
        alert_dispatcher=alerter,
        metrics_registry=reg,
    )
    client = TestClient(app, raise_server_exceptions=False)
    try:
        resp = client.post("/v1/query", json={"query": "What is shared_buffers?"}, headers={"X-API-Key": cfg.API_KEY})
        assert resp.status_code == 500
        assert resp.json() == {"detail": "Internal server error"}
        assert len(captured_calls) == 2
        assert captured_calls[0][0] == "https://hooks.example.test/errors"
        assert captured_calls[0][1]["json"]["event"] == "unhandled_exception"
        assert captured_calls[1][0] == "https://o0.ingest.sentry.io/api/42/envelope/"
        assert "sentry_key=pubkey123" in captured_calls[1][1]["headers"]["X-Sentry-Auth"]

        # Alert delivery failures must never crash the dispatcher
        broken_alerter = AlertDispatcher(
            webhook_url="https://down.example.test/hook",
            sentry_dsn="https://pubkey123@down.ingest.sentry.io/42",
            http_post=lambda *_a, **_kw: (_ for _ in ()).throw(TimeoutError("sink down")),
        )
        res = broken_alerter.send_alert(event="test", message="still safe")
        assert res == {"webhook_sent": False, "sentry_sent": False}
    finally:
        for k in list(sec_client.scan_iter(match=f"{prefix}:*")):
            sec_client.delete(k)


def test_metrics_requires_api_key_and_excludes_user_labels():
    settings = get_settings()
    sec_client = create_redis_client(settings.REDIS_SECURITY_URL, require_redis=True)
    prefix = f"evidenceflow:test:p4metricsauth:{uuid.uuid4().hex[:8]}"
    cfg = _dev_cfg()

    def ok_runner(**kw):
        return EvidenceFlowState(
            query=kw["query"],
            thread_id=kw["thread_id"],
            turn_id="turn-1",
            target_version="16",
            draft_answer="Answer [^pg16-c1].",
            l1_passed=True,
            audit_trail=[{"node": "retriever", "latency_ms": 12.0}],
        )

    reg = ObservabilityRegistry()
    app = create_app(
        rate_limiter=RedisRateLimiter(redis_client=sec_client, limit=20, window_seconds=60, prefix=f"{prefix}:rl"),
        thread_store=ThreadOwnershipStore(redis_client=sec_client, prefix=f"{prefix}:owner"),
        pipeline_runner=ok_runner,
        settings_provider=lambda: cfg,
        metrics_registry=reg,
    )
    client = TestClient(app)
    try:
        assert client.get("/metrics").status_code == 401
        assert client.get("/metrics", headers={"X-API-Key": "wrong-key"}).status_code == 401

        secret_query = "UserSecretQueryText9988 what is max_connections?"
        secret_thread = "user-secret-thread-7766"
        r = client.post(
            "/v1/query",
            json={"query": secret_query, "thread_id": secret_thread},
            headers={"X-API-Key": cfg.API_KEY},
        )
        assert r.status_code == 200

        prom = client.get("/metrics", headers={"Authorization": f"Bearer {cfg.API_KEY}"})
        assert prom.status_code == 200
        assert secret_query not in prom.text
        assert secret_thread not in prom.text
        assert "user-secret" not in prom.text.lower()
    finally:
        for k in list(sec_client.scan_iter(match=f"{prefix}:*")):
            sec_client.delete(k)


def test_alerts_for_circuit_breaker_health_and_quota_with_cooldown_and_redaction():
    settings = get_settings()
    sec_client = create_redis_client(settings.REDIS_SECURITY_URL, require_redis=True)
    prefix = f"evidenceflow:test:p4alerts:{uuid.uuid4().hex[:8]}"
    cfg = _dev_cfg()

    clock_now = [1000.0]
    sent_payloads = []

    def fake_post(url, **kwargs):
        sent_payloads.append((url, kwargs))
        return SimpleNamespace(status_code=200)

    alerter = AlertDispatcher(
        webhook_url="https://hooks.example.test/ops",
        sentry_dsn="https://pubkey123@o0.ingest.sentry.io/42",
        environment="production",
        cooldown_seconds=180.0,
        clock=lambda: clock_now[0],
        http_post=fake_post,
    )
    reg = ObservabilityRegistry()
    degraded = [True]

    def custom_health():
        return {"postgres": "ok", "redis": "unavailable" if degraded[0] else "ok"}

    app = create_app(
        rate_limiter=RedisRateLimiter(redis_client=sec_client, limit=20, window_seconds=60, prefix=f"{prefix}:rl"),
        thread_store=ThreadOwnershipStore(redis_client=sec_client, prefix=f"{prefix}:owner"),
        settings_provider=lambda: cfg,
        health_checker=custom_health,
        alert_dispatcher=alerter,
        metrics_registry=reg,
    )
    client = TestClient(app)
    try:
        # 1. /health degraded alert + cooldown deduplication
        h1 = client.get("/health")
        assert h1.status_code == 503
        assert len(sent_payloads) == 2  # 1 webhook + 1 sentry

        h2 = client.get("/health")
        assert h2.status_code == 503
        assert len(sent_payloads) == 2  # suppressed by 180s cooldown

        clock_now[0] += 181.0
        h3 = client.get("/health")
        assert h3.status_code == 503
        assert len(sent_payloads) == 4  # cooldown expired -> fires again

        # 2. Gemini 429 quota error + circuit breaker opening alerts
        class _QuotaError(RuntimeError):
            code = 429

        class _QuotaClient:
            class models:
                @staticmethod
                def generate_content(**_kw):
                    raise _QuotaError(
                        "429 RESOURCE_EXHAUSTED key=AIzaSySecretLeakTest1234567890 password=supersecret"
                    )

        cb = CircuitBreaker(failure_threshold=2, cooldown_seconds=30.0)
        res1 = invoke_gemini_with_resilience(
            client=_QuotaClient(),
            model="gemini-3.5-flash-lite",
            contents="prompt",
            max_retries=0,
            breaker=cb,
        )
        assert res1.ok is False
        assert res1.circuit_state == "closed"

        clock_now[0] += 181.0
        res2 = invoke_gemini_with_resilience(
            client=_QuotaClient(),
            model="gemini-3.5-flash-lite",
            contents="prompt",
            max_retries=0,
            breaker=cb,
        )
        assert res2.ok is False
        assert res2.circuit_state == "open"

        # 3. Alert sanitization checks: no question text, API keys, or passwords
        res_secret = alerter.send_alert(
            event="custom_sanitized_test",
            message="Leak test AIzaSySecretGoogleApiKey1234567890 password=dbpass123 postgres://u:pw99@127.0.0.1/db",
            details={
                "query": "Secret user question text",
                "password": "my-db-password",
                "api_key": "raw-api-key",
            },
        )
        assert res_secret["webhook_sent"] is True
        last_webhook = [c[1]["json"] for c in sent_payloads if "json" in c[1]][-1]
        serialized = json.dumps(last_webhook)
        assert "Secret user question text" not in serialized
        assert "my-db-password" not in serialized
        assert "raw-api-key" not in serialized
        assert "AIzaSySecret" not in serialized
        assert "dbpass123" not in serialized
        assert "pw99" not in serialized

        prom = client.get("/metrics", headers={"X-API-Key": cfg.API_KEY}).text
        assert 'evidenceflow_alerts_sent_total{event="health_degraded"} 2' in prom
        assert 'evidenceflow_alerts_sent_total{event="gemini_quota_exceeded"} 2' in prom
        assert 'evidenceflow_alerts_sent_total{event="circuit_breaker_open"} 1' in prom
    finally:
        for k in list(sec_client.scan_iter(match=f"{prefix}:*")):
            sec_client.delete(k)


def test_gemini_35_flash_lite_pricing_and_zero_cache_cost():
    default_settings = Settings(_env_file=None)
    assert default_settings.GEMINI_INPUT_USD_PER_1M == pytest.approx(0.30)
    assert default_settings.GEMINI_OUTPUT_USD_PER_1M == pytest.approx(2.50)

    sched = get_model_pricing("gemini-3.5-flash-lite")
    assert sched.input_usd_per_1m == pytest.approx(0.30)
    assert sched.output_usd_per_1m == pytest.approx(2.50)

    settings = get_settings()
    sec_client = create_redis_client(settings.REDIS_SECURITY_URL, require_redis=True)
    prefix = f"evidenceflow:test:p4price:{uuid.uuid4().hex[:8]}"
    cfg = _dev_cfg(
        GEMINI_MODEL="gemini-3.5-flash-lite",
        GEMINI_INPUT_USD_PER_1M=0.30,
        GEMINI_OUTPUT_USD_PER_1M=2.50,
    )

    def runner(**kw):
        if "cached" in kw["query"].lower():
            return EvidenceFlowState(
                query=kw["query"],
                thread_id=kw["thread_id"],
                target_version="16",
                draft_answer="Cached [^pg16-c1].",
                cache_hit=True,
                cached_layer="L1_EXACT",
                l1_passed=True,
                audit_trail=[{"node": "cache_gatekeeper", "action": "cache_hit", "cache_hit": True, "latency_ms": 5.0}],
            )
        return EvidenceFlowState(
            query=kw["query"],
            thread_id=kw["thread_id"],
            target_version="16",
            draft_answer="Live [^pg16-c1].",
            cache_hit=False,
            l1_passed=True,
            audit_trail=[
                {
                    "node": "answer_writer",
                    "usage_source": "provider",
                    "model": "gemini-3.5-flash-lite",
                    "prompt_tokens": 1000,
                    "candidate_tokens": 100,
                    "llm_status": "ok",
                    "latency_ms": 100.0,
                }
            ],
        )

    app = create_app(
        rate_limiter=RedisRateLimiter(redis_client=sec_client, limit=20, window_seconds=60, prefix=f"{prefix}:rl"),
        thread_store=ThreadOwnershipStore(redis_client=sec_client, prefix=f"{prefix}:owner"),
        pipeline_runner=runner,
        settings_provider=lambda: cfg,
    )
    client = TestClient(app)
    try:
        r_live = client.post("/v1/query", json={"query": "Live question"}, headers={"X-API-Key": cfg.API_KEY})
        assert r_live.status_code == 200
        # 1000 * 0.30/1M + 100 * 2.50/1M = 0.0003 + 0.00025 = 0.00055 USD
        assert r_live.json()["estimated_cost_usd"] == pytest.approx(0.00055, rel=1e-6)

        r_cache = client.post("/v1/query", json={"query": "Cached question"}, headers={"X-API-Key": cfg.API_KEY})
        assert r_cache.status_code == 200
        assert r_cache.json()["cache_hit"] is True
        assert r_cache.json()["estimated_cost_usd"] == 0.0
    finally:
        for k in list(sec_client.scan_iter(match=f"{prefix}:*")):
            sec_client.delete(k)


def test_log_query_text_setting_off_by_default_in_production(caplog, monkeypatch):
    prod_kwargs = {
        "_env_file": None,
        "APP_ENV": "production",
        "API_KEY": "prod-api-key-1234567890",
        "POSTGRES_PASSWORD": "prod-pg-password-9876",
        "POSTGRES_APP_PASSWORD": "prod-pgapp-password-9876",
        "NEO4J_PASSWORD": "prod-neo4j-password-9876",
        "REDIS_PASSWORD": "prod-redis-password-9876",
        "REDIS_SECURITY_PASSWORD": "prod-redis-sec-password-9876",
        "QDRANT_API_KEY": "prod-qdrant-api-key-9876",
        "MCP_AUTH_SECRET": "prod-mcp-auth-signing-secret-1234",
    }
    prod_default = Settings(**prod_kwargs, LOG_QUERY_TEXT="")
    assert prod_default.LOG_QUERY_TEXT is None
    assert prod_default.should_log_query_text() is False
    assert format_query_for_log("What is work_mem?", allow_query_text=prod_default.should_log_query_text()) == "[redacted len=17]"

    prod_override = Settings(**prod_kwargs, LOG_QUERY_TEXT=True)
    assert prod_override.should_log_query_text() is True

    dev_default = Settings(_env_file=None, APP_ENV="development")
    assert dev_default.should_log_query_text() is True
    dev_off = Settings(_env_file=None, APP_ENV="development", LOG_QUERY_TEXT=False)
    assert dev_off.should_log_query_text() is False

    # Verify cache_gatekeeper omits question text when query logging is disabled
    monkeypatch.setattr(get_settings(), "LOG_QUERY_TEXT", False)
    cm = ScopedCacheManager(default_config_version="cfg-test", default_guardrail_version="grd-test")
    db = InMemoryCorpusDatabase()
    prev_cm = get_cache_manager()
    prev_db = get_corpus_database()
    set_cache_manager(cm)
    set_corpus_database(db)
    try:
        with caplog.at_level(logging.INFO, logger="evidenceflow.graph.nodes.cache_gatekeeper"):
            cache_gatekeeper_node(EvidenceFlowState(query="UniqueLogCheckSetting what is autovacuum?"))
    finally:
        set_cache_manager(prev_cm)
        set_corpus_database(prev_db)
    assert any("[redacted len=" in rec.getMessage() for rec in caplog.records)
    assert all("UniqueLogCheckSetting" not in rec.getMessage() for rec in caplog.records)


def test_cache_hit_without_version_returns_target_version_16():
    cm = ScopedCacheManager(default_config_version="cfg-v1", default_guardrail_version="grd-v1")
    db = InMemoryCorpusDatabase({"pg16-wal-level": "hash-wal-16"})
    query = "What is the default value of wal_level?"
    cm.set_exact(
        query=query,
        answer="The default value of wal_level is replica [^pg16-wal-level].",
        citations=[
            CachedCitation(
                passage_id="pg16-wal-level",
                chunk_hash="hash-wal-16",
                title="WAL Configuration",
                source_url="pg16-wal-level",
            )
        ],
        target_versions="16",
    )

    prev_cm = get_cache_manager()
    prev_db = get_corpus_database()
    set_cache_manager(cm)
    set_corpus_database(db)
    try:
        state = EvidenceFlowState(query=query, target_version=None)
        result = cache_gatekeeper_node(state)
    finally:
        set_cache_manager(prev_cm)
        set_corpus_database(prev_db)
    assert result["cache_hit"] is True
    assert result["target_version"] == "16"
    assert result["cached_layer"] == "L1_EXACT"
