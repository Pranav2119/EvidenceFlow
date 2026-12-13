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
from evidenceflow.cache.redis_stores import create_redis_client
from evidenceflow.config import get_settings
from evidenceflow.observability.logging import (
    StructuredJsonFormatter,
    reset_log_context,
    set_log_context,
)
from evidenceflow.observability.monitoring import (
    AlertDispatcher,
    DailyBudgetTracker,
    ObservabilityRegistry,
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

        prom = client.get("/metrics")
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

        jm = client.get("/metrics?format=json")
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
        assert "evidenceflow_alerts_sent_total{event=\"budget_exceeded\"} 1" in client.get("/metrics").text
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
