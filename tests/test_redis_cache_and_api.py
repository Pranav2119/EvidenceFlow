"""
test_redis_cache_and_api.py: Phase 2 tests for Redis-backed ScopedCacheManager
and FastAPI app (API key auth, Redis per-user rate limiting, health check, query endpoint).
"""

from types import SimpleNamespace
import uuid
from fastapi.testclient import TestClient
import pytest

from evidenceflow.api.app import create_app
from evidenceflow.api.rate_limiter import RedisRateLimiter
from evidenceflow.cache.manager import ScopedCacheManager
from evidenceflow.cache.models import CachedCitation, CacheLayer
from evidenceflow.cache.redis_stores import create_redis_client
from evidenceflow.cache.validator import InMemoryCorpusDatabase, evict_stale_cache_entry, validate_cache_hit
from evidenceflow.config import get_settings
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

        # Simulate process restart with a brand-new ScopedCacheManager pointing to same Redis prefix
        cm2 = ScopedCacheManager(redis_client=redis_client, key_prefix=prefix, semantic_threshold=0.95)
        assert cm2.backend == "redis"

        l1 = cm2.get_exact("What is shared_buffers?", target_versions="16")
        assert l1 is not None
        assert l1.answer == "128MB [^pg16-sb]."
        assert l1.hit_count == 1

        # Re-reading again verifies hit_count persisted in Redis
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

        # Validator eviction + version invalidation work directly against Redis stores
        db = InMemoryCorpusDatabase({"pg16-sb": "changed_hash"})
        ok, _, stale = validate_cache_hit(l1.citations, db)
        assert ok is False and stale == ["pg16-sb"]
        evict_stale_cache_entry(cm2, stale, cache_key=l1.key)
        assert cm2.get_exact("What is shared_buffers?", target_versions="16") is None

        evicted = cm2.invalidate_by_version("16")
        assert evicted == 1  # L2 and L5 were already evicted by evict_stale_cache_entry; L3 remains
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


def test_fastapi_health_check_live_services_and_degraded_503():
    app_ok = create_app()
    client_ok = TestClient(app_ok)
    resp = client_ok.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["checks"] == {"postgres": "ok", "qdrant": "ok", "neo4j": "ok", "redis": "ok"}

    app_bad = create_app(
        health_checker=lambda: {"postgres": "ok", "qdrant": "ok", "neo4j": "ok", "redis": "error: connection refused"}
    )
    client_bad = TestClient(app_bad)
    resp_bad = client_bad.get("/health")
    assert resp_bad.status_code == 503
    assert resp_bad.json()["status"] == "degraded"


def test_fastapi_auth_and_redis_per_user_rate_limiting():
    settings = get_settings()
    redis_client = create_redis_client(settings.REDIS_URL, require_redis=True)
    rl_prefix = f"evidenceflow:test:rl:{uuid.uuid4().hex[:8]}"

    fake_cfg = SimpleNamespace(
        API_KEY="",
        API_KEYS_JSON='{"key-alice-123": {"user_id": "alice", "roles": ["reader"]}, "key-bob-456": {"user_id": "bob", "roles": ["reader"]}}',
    )
    now = 1000.0
    limiter = RedisRateLimiter(
        redis_client=redis_client,
        limit=2,
        window_seconds=30,
        prefix=rl_prefix,
        clock=lambda: now,
    )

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
    )
    client = TestClient(app)

    try:
        # 1. Missing / wrong API key -> 401
        r_no_key = client.post("/v1/query", json={"query": "What is shared_buffers?"})
        assert r_no_key.status_code == 401

        r_bad_key = client.post("/v1/query", json={"query": "What is shared_buffers?"}, headers={"X-API-Key": "wrong"})
        assert r_bad_key.status_code == 401

        # 2. Unconfigured API keys fail closed -> 401
        app_unconfigured = create_app(
            rate_limiter=limiter,
            pipeline_runner=fake_pipeline,
            settings_provider=lambda: SimpleNamespace(API_KEY="", API_KEYS_JSON=""),
        )
        assert TestClient(app_unconfigured).post(
            "/v1/query", json={"query": "What is shared_buffers?"}, headers={"X-API-Key": "key-alice-123"}
        ).status_code == 401

        # 3. Alice succeeds twice (X-API-Key and Bearer), 3rd hits 429
        r1 = client.post("/v1/query", json={"query": "What is shared_buffers?", "version": "16"}, headers={"X-API-Key": "key-alice-123"})
        assert r1.status_code == 200
        assert r1.headers["X-RateLimit-Limit"] == "2"
        assert r1.headers["X-RateLimit-Remaining"] == "1"
        assert "128MB" in r1.json()["answer"]

        r2 = client.post("/v1/query", json={"query": "What is shared_buffers?", "version": "16"}, headers={"Authorization": "Bearer key-alice-123"})
        assert r2.status_code == 200
        assert r2.headers["X-RateLimit-Remaining"] == "0"

        r3 = client.post("/v1/query", json={"query": "What is shared_buffers?", "version": "16"}, headers={"X-API-Key": "key-alice-123"})
        assert r3.status_code == 429
        assert int(r3.headers["Retry-After"]) >= 1

        # 4. Bob has an independent quota in Redis and succeeds
        r_bob = client.post("/v1/query", json={"query": "What is shared_buffers?", "version": "16"}, headers={"X-API-Key": "key-bob-456"})
        assert r_bob.status_code == 200
        assert r_bob.headers["X-RateLimit-Remaining"] == "1"

        # 5. Cache stats endpoint requires auth and reports Redis backend
        r_stats = client.get("/v1/cache/stats", headers={"X-API-Key": "key-bob-456"})
        assert r_stats.status_code == 200
        assert r_stats.json()["backend"] == "redis"

        # 6. Advancing past sliding window lets Alice query again
        now += 31.0
        r4 = client.post("/v1/query", json={"query": "What is shared_buffers?", "version": "16"}, headers={"X-API-Key": "key-alice-123"})
        assert r4.status_code == 200
    finally:
        keys = list(redis_client.scan_iter(match=f"{rl_prefix}:*"))
        if keys:
            redis_client.delete(*keys)
