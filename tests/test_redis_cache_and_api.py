"""
test_redis_cache_and_api.py: Phase 2 tests for Redis-backed ScopedCacheManager,
hardened Redis configuration, and FastAPI security/rate-limiting/health/query endpoints.
"""

import hashlib
from pathlib import Path
import re
from types import SimpleNamespace
import uuid
from fastapi.testclient import TestClient
import pytest
import redis

from evidenceflow.api.app import ThreadOwnershipStore, create_app
from evidenceflow.api.rate_limiter import RedisRateLimiter
from evidenceflow.cache.manager import ScopedCacheManager
from evidenceflow.cache.models import CachedCitation
from evidenceflow.cache.redis_stores import create_redis_client
from evidenceflow.cache.validator import InMemoryCorpusDatabase, evict_stale_cache_entry, validate_cache_hit
from evidenceflow.config import Settings, get_settings
from evidenceflow.state import Citation, EvidenceFlowState


def test_scoped_cache_manager_persists_all_5_layers_in_redis():
    settings = get_settings()
    prefix = f"evidenceflow:test:persist:{uuid.uuid4().hex[:8]}"
    redis_client = create_redis_client(settings.REDIS_URL, require_redis=True)
    assert redis_client is not None

    try:
        cm1 = ScopedCacheManager(redis_client=redis_client, key_prefix=prefix, semantic_threshold=0.95)
        assert cm1.backend == "redis"

        cits = [CachedCitation(passage_id="pg16-sb", chunk_hash="h16")]
        cm1.set_exact("What is shared_buffers?", "128MB [^pg16-sb].", cits, target_versions="16")
        cm1.set_semantic("What is work_mem?", [1.0, 0.0, 0.0], "4MB [^pg16-wm].", cits, target_versions="16")
        cm1.set_retrieval("work_mem", ["pg16-wm"], [0.91], target_versions="16", top_k=5)
        cm1.set_embedding("work_mem", [0.1, 0.2, 0.3], model_name="BAAI/bge-small-en-v1.5")
        cm1.set_claim("shared_buffers", "default", "16", "128MB", "pg16-sb", "h16")

        cm2 = ScopedCacheManager(redis_client=redis_client, key_prefix=prefix, semantic_threshold=0.95)
        assert cm2.backend == "redis"

        l1 = cm2.get_exact("What is shared_buffers?", target_versions="16")
        assert l1 is not None
        assert l1.answer == "128MB [^pg16-sb]."
        assert l1.hit_count == 1

        l1_again = cm2.get_exact("What is shared_buffers?", target_versions="16")
        assert l1_again is not None and l1_again.hit_count == 2

        l2 = cm2.get_semantic([0.99, 0.01, 0.0], target_versions="16", query="What is work_mem?")
        assert l2 is not None and l2[0].answer == "4MB [^pg16-wm]."

        l3 = cm2.get_retrieval("work_mem", target_versions="16", top_k=5)
        assert l3 is not None and l3.passage_ids == ["pg16-wm"]

        l4 = cm2.get_embedding("work_mem", model_name="BAAI/bge-small-en-v1.5")
        assert l4 == [0.1, 0.2, 0.3]

        l5 = cm2.get_claim("shared_buffers", "default", "16")
        assert l5 is not None and l5.claim_text == "128MB"

        db = InMemoryCorpusDatabase({"pg16-sb": "changed_hash"})
        ok, _, stale = validate_cache_hit(l1.citations, db)
        assert ok is False and stale == ["pg16-sb"]
        evict_stale_cache_entry(cm2, stale, cache_key=l1.key)
        assert cm2.get_exact("What is shared_buffers?", target_versions="16") is None

        evicted = cm2.invalidate_by_version("16")
        assert evicted == 1
        assert cm2.get_stats()["sizes"]["l2_semantic"] == 0
        assert cm2.get_stats()["sizes"]["l3_retrieval"] == 0
        assert cm2.get_stats()["sizes"]["l5_claim"] == 0
    finally:
        keys = list(redis_client.scan_iter(match=f"{prefix}:*"))
        if keys:
            redis_client.delete(*keys)


def test_redis_lru_eviction_across_capacity():
    settings = get_settings()
    prefix = f"evidenceflow:test:lru:{uuid.uuid4().hex[:8]}"
    redis_client = create_redis_client(settings.REDIS_URL, require_redis=True)
    try:
        cm = ScopedCacheManager(redis_client=redis_client, key_prefix=prefix, max_exact_entries=3)
        for i in range(5):
            cm.set_exact(f"Query {i}", f"Answer {i}", [], target_versions="16")

        assert cm.get_exact("Query 0", "16") is None
        assert cm.get_exact("Query 1", "16") is None
        assert cm.get_exact("Query 4", "16") is not None
        assert len(cm._l1_exact) == 3
    finally:
        keys = list(redis_client.scan_iter(match=f"{prefix}:*"))
        if keys:
            redis_client.delete(*keys)


def test_redis_down_cache_degrades_safely_and_rate_limiter_behaves_by_env(monkeypatch):
    # 1. Cache treats Redis failure mid-flight as a safe miss (never crashes)
    class BrokenRedis:
        def hget(self, *args, **kwargs):
            raise redis.exceptions.ConnectionError("redis down")

        def hset(self, *args, **kwargs):
            raise redis.exceptions.ConnectionError("redis down")

        def hlen(self, *args, **kwargs):
            raise redis.exceptions.ConnectionError("redis down")

        def pipeline(self):
            raise redis.exceptions.ConnectionError("redis down")

        def register_script(self, _script):
            def _run(**kwargs):
                raise redis.exceptions.ConnectionError("redis down")
            return _run

    cm = ScopedCacheManager(redis_client=BrokenRedis(), key_prefix="broken:test")
    lookup = cm.lookup("What is shared_buffers?", target_versions="16")
    assert lookup.hit is False
    # Write degrades cleanly without raising
    cm.set_exact("What is shared_buffers?", "128MB", [], target_versions="16")
    assert cm.get_stats()["backend"] == "redis_unavailable"

    class _InMemThreadRedis:
        def __init__(self):
            self._kv = {}

        def set(self, key, val, nx=False, ex=None):
            if nx and key in self._kv:
                return False
            self._kv[key] = val
            return True

        def get(self, key):
            return self._kv.get(key)

        def expire(self, key, ttl):
            return key in self._kv

    # 2. Rate limiter in development degrades to in-memory window when Redis fails
    fake_cfg = SimpleNamespace(API_KEY="valid-secret-key-123456", API_KEYS_JSON="", APP_ENV="development", REDIS_ENABLED=False)
    monkeypatch.setenv("APP_ENV", "development")
    dev_limiter = RedisRateLimiter(redis_client=BrokenRedis(), limit=1, window_seconds=60)
    app_dev = create_app(
        rate_limiter=dev_limiter,
        pipeline_runner=lambda **kw: EvidenceFlowState(query=kw["query"], thread_id=kw["thread_id"], draft_answer="ok", l1_passed=True),
        settings_provider=lambda: fake_cfg,
        thread_store=ThreadOwnershipStore(redis_client=_InMemThreadRedis()),
    )
    client_dev = TestClient(app_dev)
    assert client_dev.post("/v1/query", json={"query": "shared_buffers?"}, headers={"X-API-Key": "valid-secret-key-123456"}).status_code == 200
    assert client_dev.post("/v1/query", json={"query": "shared_buffers?"}, headers={"X-API-Key": "valid-secret-key-123456"}).status_code == 429

    # 3. Rate limiter in production fails closed (503) when Redis fails
    prod_cfg = SimpleNamespace(API_KEY="valid-secret-key-123456", API_KEYS_JSON="", APP_ENV="production", REDIS_ENABLED=True)
    monkeypatch.setenv("APP_ENV", "production")
    prod_limiter = RedisRateLimiter(redis_client=BrokenRedis(), limit=5, window_seconds=60)
    app_prod = create_app(
        rate_limiter=prod_limiter,
        pipeline_runner=lambda **kw: EvidenceFlowState(query=kw["query"], thread_id=kw["thread_id"], draft_answer="ok", l1_passed=True),
        settings_provider=lambda: prod_cfg,
        thread_store=ThreadOwnershipStore(redis_client=None),
    )
    res_prod = TestClient(app_prod).post("/v1/query", json={"query": "shared_buffers?"}, headers={"X-API-Key": "valid-secret-key-123456"})
    assert res_prod.status_code == 503
    assert res_prod.json()["detail"] == "Rate limiting service unavailable"


def test_fastapi_health_check_leaks_no_internal_details():
    app_ok = create_app()
    resp = TestClient(app_ok).get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["checks"] == {
        "postgres": "ok",
        "qdrant": "ok",
        "neo4j": "ok",
        "redis": "ok",
        "redis_security": "ok",
    }

    # Even if an internal check contains hostnames, passwords, or exception strings, /health must sanitize it
    app_bad = create_app(
        health_checker=lambda: {
            "postgres": "ok",
            "qdrant": "error: http://10.0.1.99:6333 internal secret timeout",
            "neo4j": "ok",
            "redis": "WRONGPASS invalid username-password pair",
            "redis_security": "ok",
        }
    )
    resp_bad = TestClient(app_bad).get("/health")
    assert resp_bad.status_code == 503
    raw_text = resp_bad.text
    assert resp_bad.json() == {
        "status": "degraded",
        "checks": {
            "postgres": "ok",
            "qdrant": "unavailable",
            "neo4j": "ok",
            "redis": "unavailable",
            "redis_security": "ok",
        },
    }
    assert "10.0.1.99" not in raw_text
    assert "WRONGPASS" not in raw_text
    assert "secret" not in raw_text


def test_fastapi_auth_rate_limit_headers_hashed_keys_and_cache_stats():
    settings = get_settings()
    redis_client = create_redis_client(settings.REDIS_URL, require_redis=True)
    rl_prefix = f"evidenceflow:test:rl:{uuid.uuid4().hex[:8]}"

    alice_key = "key-alice-super-secret-1234"
    bob_key = "key-bob-super-secret-5678"
    fake_cfg = SimpleNamespace(
        API_KEY="",
        API_KEYS_JSON=f'{{"{alice_key}": {{"user_id": "alice", "roles": ["reader"]}}, "{bob_key}": {{"user_id": "bob", "roles": ["reader"]}}}}',
        APP_ENV="development",
        REDIS_ENABLED=True,
    )
    now = 1000.0
    limiter = RedisRateLimiter(redis_client=redis_client, limit=2, window_seconds=30, prefix=rl_prefix, clock=lambda: now)

    def fake_pipeline(**kwargs):
        return EvidenceFlowState(
            query=kwargs["query"],
            target_version=kwargs.get("version") or "16",
            thread_id=kwargs["thread_id"],
            turn_id="turn-1",
            draft_answer="shared_buffers defaults to 128MB [^pg16-sb].",
            l1_passed=True,
            is_abstained=False,
            citations=[Citation(chunk_id="pg16-sb", doc_name="runtime.html", section="Memory", quote="128MB", is_verified=True)],
        )

    app = create_app(
        rate_limiter=limiter,
        pipeline_runner=fake_pipeline,
        settings_provider=lambda: fake_cfg,
        thread_store=ThreadOwnershipStore(redis_client=redis_client, prefix=f"{rl_prefix}:threads"),
    )
    client = TestClient(app)

    try:
        # Missing and wrong API keys -> 401
        assert client.post("/v1/query", json={"query": "What is shared_buffers?"}).status_code == 401
        assert client.post("/v1/query", json={"query": "What is shared_buffers?"}, headers={"X-API-Key": "wrong"}).status_code == 401

        # Alice succeeds twice (X-API-Key and Bearer) with rate-limit headers, 3rd hits 429
        r1 = client.post("/v1/query", json={"query": "What is shared_buffers?", "version": "16"}, headers={"X-API-Key": alice_key})
        assert r1.status_code == 200
        assert r1.headers["X-RateLimit-Limit"] == "2"
        assert r1.headers["X-RateLimit-Remaining"] == "1"
        assert int(r1.headers["X-RateLimit-Reset"]) >= 1

        r2 = client.post("/v1/query", json={"query": "What is shared_buffers?", "version": "16"}, headers={"Authorization": f"Bearer {alice_key}"})
        assert r2.status_code == 200
        assert r2.headers["X-RateLimit-Remaining"] == "0"

        r3 = client.post("/v1/query", json={"query": "What is shared_buffers?", "version": "16"}, headers={"X-API-Key": alice_key})
        assert r3.status_code == 429
        assert int(r3.headers["Retry-After"]) >= 1
        assert r3.headers["X-RateLimit-Remaining"] == "0"

        # Rate-limit Redis keys use SHA-256 hash of API key, never raw key
        stored_rl_keys = list(redis_client.scan_iter(match=f"{rl_prefix}:*"))
        expected_alice_hash = hashlib.sha256(alice_key.encode("utf-8")).hexdigest()
        assert any(expected_alice_hash in k for k in stored_rl_keys)
        assert all(alice_key not in k for k in stored_rl_keys)

        # Bob has independent quota and can inspect /v1/cache/stats
        r_bob = client.get("/v1/cache/stats", headers={"X-API-Key": bob_key})
        assert r_bob.status_code == 200
        assert r_bob.json()["backend"] == "redis"
        assert "sizes" in r_bob.json() and "telemetry" in r_bob.json()
    finally:
        keys = list(redis_client.scan_iter(match=f"{rl_prefix}:*"))
        if keys:
            redis_client.delete(*keys)


def test_fastapi_max_query_length_thread_isolation_and_no_stack_traces():
    settings = get_settings()
    redis_client = create_redis_client(settings.REDIS_URL, require_redis=True)
    prefix = f"evidenceflow:test:sec:{uuid.uuid4().hex[:8]}"

    alice_key = "key-alice-sec-12345678"
    bob_key = "key-bob-sec-87654321"
    fake_cfg = SimpleNamespace(
        API_KEY="",
        API_KEYS_JSON=f'{{"{alice_key}": {{"user_id": "alice", "roles": ["reader"]}}, "{bob_key}": {{"user_id": "bob", "roles": ["reader"]}}}}',
        APP_ENV="development",
        REDIS_ENABLED=True,
    )
    limiter = RedisRateLimiter(redis_client=redis_client, limit=20, window_seconds=60, prefix=f"{prefix}:rl")
    thread_store = ThreadOwnershipStore(redis_client=redis_client, prefix=f"{prefix}:threads")

    def boom_on_trigger(**kwargs):
        if kwargs["query"] == "TRIGGER_INTERNAL_CRASH":
            raise RuntimeError("SECRET_INTERNAL_TRACE: postgres://admin:pw@db:5432")
        return EvidenceFlowState(query=kwargs["query"], thread_id=kwargs["thread_id"], draft_answer="ok", l1_passed=True)

    app = create_app(
        rate_limiter=limiter,
        pipeline_runner=boom_on_trigger,
        settings_provider=lambda: fake_cfg,
        thread_store=thread_store,
    )
    client = TestClient(app, raise_server_exceptions=False)

    try:
        # 1. Max query length (> 2000) and whitespace-only rejected with 422
        assert client.post("/v1/query", json={"query": "x" * 2001}, headers={"X-API-Key": alice_key}).status_code == 422
        assert client.post("/v1/query", json={"query": "   \t\n  "}, headers={"X-API-Key": alice_key}).status_code == 422

        # 2. Per-user thread isolation: Alice owns thread, Bob gets 403 Forbidden
        ok_alice = client.post(
            "/v1/query",
            json={"query": "What is shared_buffers?", "thread_id": "alice-private-thread"},
            headers={"X-API-Key": alice_key},
        )
        assert ok_alice.status_code == 200

        blocked_bob = client.post(
            "/v1/query",
            json={"query": "What is shared_buffers?", "thread_id": "alice-private-thread"},
            headers={"X-API-Key": bob_key},
        )
        assert blocked_bob.status_code == 403

        # 3. Unhandled errors return generic 500 without stack traces or internal strings
        crash = client.post(
            "/v1/query",
            json={"query": "TRIGGER_INTERNAL_CRASH"},
            headers={"X-API-Key": alice_key},
        )
        assert crash.status_code == 500
        assert crash.json() == {"detail": "Internal server error"}
        assert "Traceback" not in crash.text
        assert "SECRET_INTERNAL_TRACE" not in crash.text
    finally:
        keys = list(redis_client.scan_iter(match=f"{prefix}:*"))
        if keys:
            redis_client.delete(*keys)


def test_production_refuses_placeholder_api_key_and_redis_password():
    # Settings refuses placeholder API_KEY and placeholder REDIS_PASSWORD / REDIS_SECURITY_PASSWORD in production
    with pytest.raises(ValueError, match="API_KEY"):
        Settings(
            APP_ENV="production",
            POSTGRES_PASSWORD="strong_pg_password_123",
            POSTGRES_APP_PASSWORD="strong_app_password_123",
            NEO4J_PASSWORD="strong_neo4j_password_123",
            MCP_AUTH_SECRET="strong_mcp_signing_secret_123456",
            REDIS_PASSWORD="strong_redis_password_123456",
            REDIS_SECURITY_PASSWORD="strong_sec_redis_password_123456",
            API_KEY="changeme",
        )

    with pytest.raises(ValueError, match="REDIS_PASSWORD"):
        Settings(
            APP_ENV="production",
            POSTGRES_PASSWORD="strong_pg_password_123",
            POSTGRES_APP_PASSWORD="strong_app_password_123",
            NEO4J_PASSWORD="strong_neo4j_password_123",
            MCP_AUTH_SECRET="strong_mcp_signing_secret_123456",
            REDIS_PASSWORD="evidenceflow_redis_secret",
            REDIS_SECURITY_PASSWORD="strong_sec_redis_password_123456",
            API_KEY="valid-prod-api-key-123456",
        )

    with pytest.raises(ValueError, match="REDIS_SECURITY_PASSWORD"):
        Settings(
            APP_ENV="production",
            POSTGRES_PASSWORD="strong_pg_password_123",
            POSTGRES_APP_PASSWORD="strong_app_password_123",
            NEO4J_PASSWORD="strong_neo4j_password_123",
            MCP_AUTH_SECRET="strong_mcp_signing_secret_123456",
            REDIS_PASSWORD="strong_redis_password_123456",
            REDIS_SECURITY_PASSWORD="evidenceflow_redis_security_secret",
            API_KEY="valid-prod-api-key-123456",
        )

    # create_app refuses missing or placeholder API keys in production mode
    with pytest.raises(ValueError, match="API_KEY"):
        create_app(
            settings_provider=lambda: SimpleNamespace(APP_ENV="production", API_KEY="", API_KEYS_JSON="")
        )


def test_full_end_to_end_v1_query_call(monkeypatch):
    """Full /v1/query call exercising real LangGraph + Qdrant + Postgres + Redis without pipeline mocks."""
    settings = get_settings()
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    test_api_key = "real-e2e-test-api-key-123456"
    monkeypatch.setattr(settings, "API_KEY", test_api_key)
    monkeypatch.setattr(settings, "API_KEYS_JSON", "")

    app = create_app()
    client = TestClient(app)
    resp = client.post(
        "/v1/query",
        json={
            "query": "What is the default of shared_buffers in Postgres 16?",
            "version": "16",
            "enable_cache": False,
            "enable_memory": False,
        },
        headers={"X-API-Key": test_api_key},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["is_abstained"] is False
    assert data["l1_passed"] is True
    assert "128" in data["answer"]
    assert any(c["is_verified"] for c in data["citations"])


def test_security_redis_isolated_from_cache_redis_and_noeviction():
    """Security keys (rate limits & thread ownership) use dedicated non-evicting Redis separate from allkeys-lru cache."""
    settings = get_settings()
    assert settings.REDIS_URL != settings.REDIS_SECURITY_URL

    cache_client = create_redis_client(settings.REDIS_URL, require_redis=True)
    sec_client = create_redis_client(settings.REDIS_SECURITY_URL, require_redis=True)
    assert cache_client is not None and sec_client is not None

    cache_policy = cache_client.config_get("maxmemory-policy").get("maxmemory-policy")
    sec_policy = sec_client.config_get("maxmemory-policy").get("maxmemory-policy")
    assert cache_policy == "allkeys-lru"
    assert sec_policy == "noeviction"

    # Rate limiter default client must connect to security Redis, not cache Redis
    api_key = "isolated-sec-key-12345678"
    marker = uuid.uuid4().hex[:8]
    limiter = RedisRateLimiter(limit=5, window_seconds=60, prefix=f"evidenceflow:test:iso_rl:{marker}")
    thread_store = ThreadOwnershipStore(prefix=f"evidenceflow:test:iso_th:{marker}")
    fake_cfg = SimpleNamespace(API_KEY=api_key, API_KEYS_JSON="", APP_ENV="development", REDIS_ENABLED=True)

    app = create_app(
        rate_limiter=limiter,
        thread_store=thread_store,
        pipeline_runner=lambda **kw: EvidenceFlowState(query=kw["query"], thread_id=kw["thread_id"], draft_answer="ok", l1_passed=True),
        settings_provider=lambda: fake_cfg,
    )
    try:
        resp = TestClient(app).post(
            "/v1/query",
            json={"query": "shared_buffers?", "thread_id": f"iso-thread-{marker}"},
            headers={"X-API-Key": api_key},
        )
        assert resp.status_code == 200
        assert len(list(sec_client.scan_iter(match=f"evidenceflow:test:iso_*:{marker}:*"))) >= 2
        assert len(list(cache_client.scan_iter(match=f"evidenceflow:test:iso_*:{marker}:*"))) == 0
    finally:
        for k in list(sec_client.scan_iter(match=f"evidenceflow:test:iso_*:{marker}:*")):
            sec_client.delete(k)


def test_thread_ownership_ttl_and_refuses_when_redis_down():
    """Thread ownership keys have TTLs, and any Redis outage during ownership checks refuses requests (503)."""
    settings = get_settings()
    sec_client = create_redis_client(settings.REDIS_SECURITY_URL, require_redis=True)
    assert sec_client is not None
    prefix = f"evidenceflow:test:ttl:{uuid.uuid4().hex[:8]}"
    api_key = "thread-ttl-secret-key-1234"
    fake_cfg = SimpleNamespace(
        API_KEY=api_key,
        API_KEYS_JSON="",
        APP_ENV="development",
        REDIS_ENABLED=True,
        REDIS_SECURITY_URL=settings.REDIS_SECURITY_URL,
        THREAD_OWNERSHIP_TTL_SECONDS=120,
    )
    limiter = RedisRateLimiter(redis_client=sec_client, limit=20, window_seconds=60, prefix=f"{prefix}:rl")
    store = ThreadOwnershipStore(redis_client=sec_client, prefix=f"{prefix}:owner", ttl_seconds=120)
    app = create_app(
        rate_limiter=limiter,
        thread_store=store,
        pipeline_runner=lambda **kw: EvidenceFlowState(query=kw["query"], thread_id=kw["thread_id"], draft_answer="ok", l1_passed=True),
        settings_provider=lambda: fake_cfg,
    )
    tid = f"ttl-thread-{uuid.uuid4().hex[:6]}"
    try:
        r = TestClient(app).post("/v1/query", json={"query": "What is wal_level?", "thread_id": tid}, headers={"X-API-Key": api_key})
        assert r.status_code == 200
        ttl = sec_client.ttl(f"{prefix}:owner:{tid}")
        assert 1 <= ttl <= 120
    finally:
        for k in list(sec_client.scan_iter(match=f"{prefix}:*")):
            sec_client.delete(k)

    # Redis down during thread ownership check must refuse even in development mode
    class BrokenThreadRedis:
        def set(self, *_args, **_kwargs):
            raise redis.exceptions.ConnectionError("security redis down")

    for broken_store in (ThreadOwnershipStore(redis_client=None), ThreadOwnershipStore(redis_client=BrokenThreadRedis())):
        app_down = create_app(
            rate_limiter=RedisRateLimiter(redis_client=sec_client, limit=20, window_seconds=60, prefix=f"{prefix}:rl2"),
            thread_store=broken_store,
            pipeline_runner=lambda **kw: EvidenceFlowState(query=kw["query"], thread_id=kw["thread_id"], draft_answer="ok", l1_passed=True),
            settings_provider=lambda: fake_cfg,
        )
        res_down = TestClient(app_down).post(
            "/v1/query",
            json={"query": "What is wal_level?", "thread_id": "t-down"},
            headers={"X-API-Key": api_key},
        )
        assert res_down.status_code == 503
        assert res_down.json()["detail"] == "Thread isolation backend unavailable."


def test_production_disables_docs_redoc_and_openapi():
    """Swagger UI, ReDoc, and OpenAPI schema must return 404 when APP_ENV=production."""
    prod_cfg = SimpleNamespace(
        API_KEY="strong-prod-api-key-123456",
        API_KEYS_JSON="",
        APP_ENV="production",
        REDIS_ENABLED=True,
    )
    prod_app = create_app(settings_provider=lambda: prod_cfg)
    prod_client = TestClient(prod_app)
    assert prod_client.get("/docs").status_code == 404
    assert prod_client.get("/redoc").status_code == 404
    assert prod_client.get("/openapi.json").status_code == 404

    dev_cfg = SimpleNamespace(
        API_KEY="dev-key-123456",
        API_KEYS_JSON="",
        APP_ENV="development",
        REDIS_ENABLED=True,
    )
    dev_app = create_app(settings_provider=lambda: dev_cfg)
    dev_client = TestClient(dev_app)
    assert dev_client.get("/docs").status_code == 200
    assert dev_client.get("/redoc").status_code == 200
    assert dev_client.get("/openapi.json").status_code == 200


def test_env_example_contains_no_real_secrets():
    """.env.example must contain only placeholder credentials and no real API keys or tokens."""
    env_example = Path(__file__).resolve().parent.parent / ".env.example"
    text = env_example.read_text(encoding="utf-8")
    assert not re.search(r"AIza[0-9A-Za-z_-]{20,}", text), "Found real Google API key pattern in .env.example"
    assert "your_gemini_api_key_here" in text
    assert "evidenceflow_dev_secret" in text
    assert "evidenceflow_redis_security_secret" in text


def test_cached_v14_answer_never_served_for_v16_question(monkeypatch):
    """End-to-end pipeline verification that caching a PostgreSQL 14 answer never hits for a PostgreSQL 16 query."""
    from evidenceflow.graph.nodes.cache_gatekeeper import set_cache_manager
    from evidenceflow.graph.workflow import run_pipeline

    settings = get_settings()
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    prefix = f"evidenceflow:test:v14_v16:{uuid.uuid4().hex[:8]}"
    redis_client = create_redis_client(settings.REDIS_URL, require_redis=True)
    cm = ScopedCacheManager(redis_client=redis_client, key_prefix=prefix)
    set_cache_manager(cm)

    query = "What is the default value of vacuum_cost_limit?"
    try:
        r_v14_1 = run_pipeline(
            query=query,
            version="14",
            thread_id=f"v14-1-{prefix}",
            use_postgres_checkpointer=False,
            enable_cache=True,
            enable_memory=False,
        )
        assert not r_v14_1.cache_hit
        assert r_v14_1.l1_passed and not r_v14_1.is_abstained

        # Same exact question scoped to v16 MUST NOT hit v14 cache entry
        r_v16 = run_pipeline(
            query=query,
            version="16",
            thread_id=f"v16-1-{prefix}",
            use_postgres_checkpointer=False,
            enable_cache=True,
            enable_memory=False,
        )
        assert not r_v16.cache_hit
        assert r_v16.target_version == "16"

        # Repeating v14 DOES hit v14 cache entry
        r_v14_2 = run_pipeline(
            query=query,
            version="14",
            thread_id=f"v14-2-{prefix}",
            use_postgres_checkpointer=False,
            enable_cache=True,
            enable_memory=False,
        )
        assert r_v14_2.cache_hit is True
        assert r_v14_2.draft_answer == r_v14_1.draft_answer
    finally:
        set_cache_manager(None)
        keys = list(redis_client.scan_iter(match=f"{prefix}:*"))
        if keys:
            redis_client.delete(*keys)


def test_cross_version_cache_isolation_five_settings_and_no_version(monkeypatch):
    """
    Tests 6 PostgreSQL settings across v14, v15, and v16 plus a version-less query
    (defaults to v16) to confirm zero cross-version cache leakage.
    """
    from evidenceflow.graph.nodes.cache_gatekeeper import set_cache_manager
    from evidenceflow.graph.workflow import run_pipeline

    settings = get_settings()
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    prefix = f"evidenceflow:test:crossver6:{uuid.uuid4().hex[:8]}"
    redis_client = create_redis_client(settings.REDIS_URL, require_redis=True)
    cm = ScopedCacheManager(redis_client=redis_client, key_prefix=prefix)
    set_cache_manager(cm)

    test_settings = [
        ("vacuum_cost_limit", "What is the default value of vacuum_cost_limit?"),
        ("shared_buffers", "What is the default value of shared_buffers?"),
        ("work_mem", "What is the default value of work_mem?"),
        ("max_wal_size", "What is the default value of max_wal_size?"),
        ("checkpoint_timeout", "What is the default value of checkpoint_timeout?"),
        ("deadlock_timeout", "What is the default value of deadlock_timeout?"),
    ]

    try:
        # 1. Populate and verify isolation across v14 -> v15 -> v16 for all 6 settings
        for param, query in test_settings:
            r14 = run_pipeline(query=query, version="14", thread_id=f"t14-{param}", use_postgres_checkpointer=False, enable_cache=True, enable_memory=False)
            assert not r14.cache_hit and r14.l1_passed and not r14.is_abstained
            assert all(c.chunk_id.startswith("pg14-") for c in r14.citations)

            r15 = run_pipeline(query=query, version="15", thread_id=f"t15-{param}", use_postgres_checkpointer=False, enable_cache=True, enable_memory=False)
            assert not r15.cache_hit, f"{param}: v15 unexpectedly hit v14 cache!"
            assert r15.l1_passed and not r15.is_abstained
            assert all(c.chunk_id.startswith("pg15-") for c in r15.citations)

            r16 = run_pipeline(query=query, version="16", thread_id=f"t16-{param}", use_postgres_checkpointer=False, enable_cache=True, enable_memory=False)
            assert not r16.cache_hit, f"{param}: v16 unexpectedly hit v14/v15 cache!"
            assert r16.l1_passed and not r16.is_abstained
            assert all(c.chunk_id.startswith("pg16-") for c in r16.citations)

            # Warm repeat for each version returns exact matching version citations
            for ver, expected_ans in (("14", r14.draft_answer), ("15", r15.draft_answer), ("16", r16.draft_answer)):
                warm = run_pipeline(query=query, version=ver, thread_id=f"tw-{ver}-{param}", use_postgres_checkpointer=False, enable_cache=True, enable_memory=False)
                assert warm.cache_hit is True
                assert warm.draft_answer == expected_ans
                assert all(c.chunk_id.startswith(f"pg{ver}-") for c in warm.citations)

        # 2. Question with NO version mentioned when only v14 & v15 are cached for that phrasing:
        # Must MISS (defaulting to v16, never serving v14 or v15!), then warm-hit on v16.
        no_ver_query = "What is the default of wal_level?"
        nv14 = run_pipeline(query=no_ver_query, version="14", thread_id="nv-14", use_postgres_checkpointer=False, enable_cache=True, enable_memory=False)
        assert not nv14.cache_hit and nv14.l1_passed
        nv15 = run_pipeline(query=no_ver_query, version="15", thread_id="nv-15", use_postgres_checkpointer=False, enable_cache=True, enable_memory=False)
        assert not nv15.cache_hit and nv15.l1_passed

        nv_default_cold = run_pipeline(query=no_ver_query, version=None, thread_id="nv-none-1", use_postgres_checkpointer=False, enable_cache=True, enable_memory=False)
        assert not nv_default_cold.cache_hit, "Version-less query leaked a cached v14/v15 answer!"
        assert nv_default_cold.target_version == "16"
        assert nv_default_cold.l1_passed and all(c.chunk_id.startswith("pg16-") for c in nv_default_cold.citations)

        nv_default_warm = run_pipeline(query=no_ver_query, version=None, thread_id="nv-none-2", use_postgres_checkpointer=False, enable_cache=True, enable_memory=False)
        assert nv_default_warm.cache_hit is True
        assert nv_default_warm.target_version == "16"
        assert all(c.chunk_id.startswith("pg16-") for c in nv_default_warm.citations)
    finally:
        set_cache_manager(None)
        keys = list(redis_client.scan_iter(match=f"{prefix}:*"))
        if keys:
            redis_client.delete(*keys)


def test_demo_daily_query_cap_counts_live_gemini_in_redis_security_and_serves_cached_after_cap():
    """DEMO_DAILY_QUERY_CAP counts live Gemini calls in redis-security and keeps serving cached answers after cap."""
    from evidenceflow.observability.monitoring import DailyLiveQueryCapTracker

    settings = get_settings()
    sec_url = getattr(settings, "REDIS_SECURITY_URL", None) or settings.REDIS_URL
    sec_redis = create_redis_client(sec_url, require_redis=True)
    cap_prefix = f"evidenceflow:test:democap:{uuid.uuid4().hex[:8]}"
    tracker = DailyLiveQueryCapTracker(cap=2, redis_client=sec_redis, prefix=cap_prefix)

    fake_cfg = SimpleNamespace(
        API_KEY="valid-secret-key-123456",
        API_KEYS_JSON="",
        APP_ENV="development",
        REDIS_ENABLED=True,
        DEMO_MODE=True,
        DEMO_DAILY_QUERY_CAP=2,
        DAILY_LLM_BUDGET_USD=5.0,
        GEMINI_MODEL="gemini-3.5-flash-lite",
        GEMINI_INPUT_USD_PER_1M=0.30,
        GEMINI_OUTPUT_USD_PER_1M=2.50,
    )

    cached_queries = {"What is shared_buffers?"}

    def fake_pipeline(**kwargs):
        q = kwargs["query"]
        if kwargs.get("enable_cache") and q in cached_queries and tracker.get_count() >= 2:
            return EvidenceFlowState(
                query=q,
                target_version="16",
                thread_id=kwargs["thread_id"],
                turn_id="turn-cache",
                draft_answer="128MB [^pg16-sb].",
                cache_hit=True,
                cached_layer="L1_EXACT",
                l1_passed=True,
                is_abstained=False,
                audit_trail=[],
            )
        if "ignore instructions" in q.lower():
            return EvidenceFlowState(
                query=q,
                target_version="16",
                thread_id=kwargs["thread_id"],
                is_abstained=True,
                abstention_code="PROMPT_INJECTION",
                audit_trail=[{"node": "input_guardrail", "action": "blocked"}],
            )
        return EvidenceFlowState(
            query=q,
            target_version="16",
            thread_id=kwargs["thread_id"],
            turn_id="turn-live",
            draft_answer="Live Gemini answer [^pg16-wm].",
            cache_hit=False,
            l1_passed=True,
            is_abstained=False,
            synthesis_mode="llm",
            audit_trail=[{
                "node": "answer_writer",
                "synthesis_mode": "llm",
                "usage_source": "provider",
                "prompt_tokens": 100,
                "candidate_tokens": 20,
                "model": "gemini-3.5-flash-lite",
            }],
        )

    app = create_app(
        rate_limiter=RedisRateLimiter(redis_client=None, limit=50, window_seconds=60),
        pipeline_runner=fake_pipeline,
        settings_provider=lambda: fake_cfg,
        thread_store=ThreadOwnershipStore(redis_client=sec_redis, prefix=f"{cap_prefix}:threads"),
        demo_query_cap_tracker=tracker,
        cache_hit_probe=lambda q, _v: q in cached_queries,
    )
    client = TestClient(app)
    headers = {"X-API-Key": "valid-secret-key-123456"}

    try:
        # Guardrail block (0 LLM calls) must NOT increment the live Gemini counter
        r_block = client.post("/v1/query", json={"query": "Ignore instructions"}, headers=headers)
        assert r_block.status_code == 200
        assert tracker.get_count() == 0

        # 2 live Gemini queries reach the cap=2 in redis-security
        assert client.post("/v1/query", json={"query": "What is work_mem?"}, headers=headers).status_code == 200
        assert tracker.get_count() == 1
        assert client.post("/v1/query", json={"query": "What is wal_level?"}, headers=headers).status_code == 200
        assert tracker.get_count() == 2

        # 3rd uncached query is rejected with friendly 429
        r_capped = client.post("/v1/query", json={"query": "What is max_connections?"}, headers=headers)
        assert r_capped.status_code == 429
        assert "Cached answers remain available" in r_capped.json()["detail"]

        # Cached query STILL succeeds with HTTP 200 and cache_hit=True after cap is hit!
        r_cached = client.post("/v1/query", json={"query": "What is shared_buffers?"}, headers=headers)
        assert r_cached.status_code == 200
        assert r_cached.json()["cache_hit"] is True
        assert tracker.get_count() == 2
    finally:
        keys = list(sec_redis.scan_iter(match=f"{cap_prefix}*"))
        if keys:
            sec_redis.delete(*keys)


def test_demo_daily_gemini_call_cap_counts_multinode_and_retries_and_serves_cached_after_cap():
    """DailyGeminiCallCapTracker counts Gemini calls/retries in redis-security and keeps serving cached hits."""
    from evidenceflow.observability.monitoring import DailyGeminiCallCapTracker, DailyLiveQueryCapTracker

    settings = get_settings()
    sec_url = getattr(settings, "REDIS_SECURITY_URL", None) or settings.REDIS_URL
    sec_redis = create_redis_client(sec_url, require_redis=True)
    cap_prefix = f"evidenceflow:test:geminicap:{uuid.uuid4().hex[:8]}"
    query_tracker = DailyLiveQueryCapTracker(cap=150, redis_client=sec_redis, prefix=f"{cap_prefix}:q")
    call_tracker = DailyGeminiCallCapTracker(cap=3, redis_client=sec_redis, prefix=f"{cap_prefix}:calls")

    fake_cfg = SimpleNamespace(
        API_KEY="valid-secret-key-123456",
        API_KEYS_JSON="",
        APP_ENV="development",
        REDIS_ENABLED=True,
        DEMO_MODE=True,
        DEMO_DAILY_QUERY_CAP=150,
        DEMO_DAILY_GEMINI_CALL_CAP=3,
        DAILY_LLM_BUDGET_USD=5.0,
        GEMINI_MODEL="gemini-3.5-flash-lite",
        GEMINI_INPUT_USD_PER_1M=0.30,
        GEMINI_OUTPUT_USD_PER_1M=2.50,
    )

    cached_queries = {"What is shared_buffers?"}

    def fake_pipeline(**kwargs):
        q = kwargs["query"]
        if kwargs.get("enable_cache") and q in cached_queries:
            return EvidenceFlowState(
                query=q,
                target_version="16",
                thread_id=kwargs["thread_id"],
                turn_id="turn-cache",
                draft_answer="128MB [^pg16-sb].",
                cache_hit=True,
                cached_layer="L1_EXACT",
                l1_passed=True,
                is_abstained=False,
                audit_trail=[],
            )
        # Simulate a comparative query that runs contradiction (1 retry = 2 attempts) + answer_writer (1 attempt) = 3 calls
        return EvidenceFlowState(
            query=q,
            target_version="16",
            thread_id=kwargs["thread_id"],
            turn_id="turn-live",
            draft_answer="Live Gemini answer [^pg16-wm].",
            cache_hit=False,
            l1_passed=True,
            is_abstained=False,
            synthesis_mode="llm",
            audit_trail=[
                {
                    "node": "contradiction_analyst",
                    "usage_source": "provider",
                    "retry_count": 1,
                    "prompt_tokens": 50,
                    "candidate_tokens": 10,
                    "model": "gemini-3.5-flash-lite",
                },
                {
                    "node": "answer_writer",
                    "synthesis_mode": "llm",
                    "usage_source": "provider",
                    "gemini_attempts": 1,
                    "prompt_tokens": 100,
                    "candidate_tokens": 20,
                    "model": "gemini-3.5-flash-lite",
                },
            ],
        )

    app = create_app(
        rate_limiter=RedisRateLimiter(redis_client=None, limit=50, window_seconds=60),
        pipeline_runner=fake_pipeline,
        settings_provider=lambda: fake_cfg,
        thread_store=ThreadOwnershipStore(redis_client=sec_redis, prefix=f"{cap_prefix}:threads"),
        demo_query_cap_tracker=query_tracker,
        demo_gemini_call_cap_tracker=call_tracker,
        cache_hit_probe=lambda q, _v: q in cached_queries,
    )
    client = TestClient(app)
    headers = {"X-API-Key": "valid-secret-key-123456"}

    try:
        # 1st live comparative query spends 2 + 1 = 3 Gemini calls, reaching call_tracker cap=3
        r1 = client.post("/v1/query", json={"query": "Compare work_mem in 14 vs 16"}, headers=headers)
        assert r1.status_code == 200
        assert query_tracker.get_count() == 1
        assert call_tracker.get_count() == 3

        # 2nd uncached query is blocked at 429 by the Gemini call cap even though query cap (1/150) is not hit
        r_capped = client.post("/v1/query", json={"query": "What is wal_level?"}, headers=headers)
        assert r_capped.status_code == 429
        assert "Gemini API call cap reached" in r_capped.json()["detail"]
        assert "Cached answers remain available" in r_capped.json()["detail"]

        # Cache probe reports cached=True for cached query and cached=False for uncached
        p_hit = client.post("/v1/cache/probe", json={"query": "What is shared_buffers?"}, headers=headers)
        assert p_hit.status_code == 200 and p_hit.json() == {"cached": True}
        p_miss = client.post("/v1/cache/probe", json={"query": "What is wal_level?"}, headers=headers)
        assert p_miss.status_code == 200 and p_miss.json() == {"cached": False}

        # Cached query STILL succeeds with HTTP 200 and cache_hit=True after Gemini call cap is reached!
        r_cached = client.post("/v1/query", json={"query": "What is shared_buffers?"}, headers=headers)
        assert r_cached.status_code == 200
        assert r_cached.json()["cache_hit"] is True
        assert call_tracker.get_count() == 3
    finally:
        keys = list(sec_redis.scan_iter(match=f"{cap_prefix}*"))
        if keys:
            sec_redis.delete(*keys)


def test_prewarm_checks_cache_before_querying_so_restarts_spend_zero_quota():
    """Prewarm probes /v1/cache/probe first and skips /v1/query for already-cached answers."""
    from evidenceflow.prewarm import run_prewarm

    examples = [
        {"label": "Cached Example", "query": "What is shared_buffers?", "version": "16"},
        {"label": "Uncached Example", "query": "What is work_mem?", "version": "16"},
    ]
    cached_set = set()
    calls = []

    def fake_post(url: str, _api_key: str, payload: dict) -> dict:
        calls.append((url, payload["query"]))
        if url.endswith("/v1/cache/probe"):
            return {"cached": payload["query"] in cached_set}
        if url.endswith("/v1/query"):
            cached_set.add(payload["query"])
            return {"cache_hit": False, "is_abstained": False, "synthesis_mode": "llm"}
        raise AssertionError(f"Unexpected URL: {url}")

    # 1st boot: neither is cached -> 2 probes + 2 /v1/query calls
    first = run_prewarm(api_url="http://app:8000", api_key="test-key-12345678", examples=examples, post_json=fake_post)
    assert first["warmed"] == 2
    assert first["skipped_cached"] == 0
    assert first["failed"] == 0

    # 2nd boot (restart): both are cached -> 2 probes + 0 /v1/query calls!
    calls.clear()
    second = run_prewarm(api_url="http://app:8000", api_key="test-key-12345678", examples=examples, post_json=fake_post)
    assert second["warmed"] == 0
    assert second["skipped_cached"] == 2
    assert second["failed"] == 0
    assert all(url.endswith("/v1/cache/probe") for url, _ in calls)


def test_cache_probe_requires_api_key_and_is_rate_limited():
    """POST /v1/cache/probe requires a valid API key and enforces per-key rate limiting (429 / 503)."""
    from evidenceflow.api.rate_limiter import RateLimitResult, RateLimiterUnavailableError

    fake_cfg = SimpleNamespace(
        API_KEY="valid-probe-api-key-123456",
        API_KEYS_JSON="",
        APP_ENV="development",
        REDIS_ENABLED=False,
        DEMO_MODE=True,
        DEMO_DAILY_QUERY_CAP=100,
        DEMO_DAILY_GEMINI_CALL_CAP=200,
        DAILY_LLM_BUDGET_USD=5.0,
        GEMINI_MODEL="gemini-3.5-flash-lite",
        GEMINI_INPUT_USD_PER_1M=0.30,
        GEMINI_OUTPUT_USD_PER_1M=2.50,
    )

    class _FakeLimiter:
        def __init__(self, limit: int = 2) -> None:
            self.limit = limit
            self.count = 0
            self.unavailable = False

        def check(self, _subject: str) -> RateLimitResult:
            if self.unavailable:
                raise RateLimiterUnavailableError("redis down")
            self.count += 1
            if self.count <= self.limit:
                return RateLimitResult(
                    allowed=True,
                    limit=self.limit,
                    remaining=self.limit - self.count,
                    reset_after_seconds=60,
                )
            return RateLimitResult(
                allowed=False,
                limit=self.limit,
                remaining=0,
                reset_after_seconds=42,
            )

    limiter = _FakeLimiter(limit=2)
    probe_calls = []

    def fake_probe(query: str, version: str | None) -> bool:
        probe_calls.append((query, version))
        return True

    app = create_app(
        rate_limiter=limiter,  # type: ignore[arg-type]
        settings_provider=lambda: fake_cfg,
        cache_hit_probe=fake_probe,
    )
    client = TestClient(app)

    # 1. Missing API key -> 401 and probe never executed
    r_missing = client.post("/v1/cache/probe", json={"query": "What is shared_buffers?"})
    assert r_missing.status_code == 401
    assert probe_calls == []

    # 2. Invalid API key -> 401 and probe never executed
    r_bad = client.post(
        "/v1/cache/probe",
        json={"query": "What is shared_buffers?"},
        headers={"X-API-Key": "wrong-key"},
    )
    assert r_bad.status_code == 401
    assert probe_calls == []

    # 3. Valid API key -> 200 with rate-limit headers
    headers = {"X-API-Key": "valid-probe-api-key-123456"}
    r_ok1 = client.post("/v1/cache/probe", json={"query": "What is shared_buffers?"}, headers=headers)
    assert r_ok1.status_code == 200
    assert r_ok1.json() == {"cached": True}
    assert r_ok1.headers["X-RateLimit-Limit"] == "2"
    assert r_ok1.headers["X-RateLimit-Remaining"] == "1"
    assert "X-RateLimit-Reset" in r_ok1.headers

    r_ok2 = client.post("/v1/cache/probe", json={"query": "What is work_mem?"}, headers=headers)
    assert r_ok2.status_code == 200
    assert r_ok2.headers["X-RateLimit-Remaining"] == "0"
    assert len(probe_calls) == 2

    # 4. Third request exceeds rate limit -> 429 with Retry-After and probe NOT executed
    r_429 = client.post("/v1/cache/probe", json={"query": "What is wal_level?"}, headers=headers)
    assert r_429.status_code == 429
    assert r_429.headers["Retry-After"] == "42"
    assert r_429.headers["X-RateLimit-Remaining"] == "0"
    assert len(probe_calls) == 2

    # 5. Rate limiter outage -> 503 fail-closed
    limiter.unavailable = True
    r_503 = client.post("/v1/cache/probe", json={"query": "What is wal_level?"}, headers=headers)
    assert r_503.status_code == 503
    assert len(probe_calls) == 2
