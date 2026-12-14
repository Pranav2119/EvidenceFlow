"""
test_hybrid_retrieval_phase5.py: Tests for Phase 5 Qdrant native hybrid retrieval,
cross-encoder reranking, calibrated cutoff, legacy flag fallback, and pre-computed sparse+dense bundle.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from evidenceflow import bootstrap
from evidenceflow.cache.key_generator import generate_retrieval_key, generate_scope_key
from evidenceflow.cache.manager import ScopedCacheManager
from evidenceflow.cache.redis_stores import create_redis_client
from evidenceflow.config import Settings, get_settings
from evidenceflow.graph.nodes.cache_gatekeeper import set_cache_manager
from evidenceflow.graph.nodes.retriever import retriever_node
from evidenceflow.graph.workflow import run_pipeline
from evidenceflow.ingestion import index_qdrant
from evidenceflow.state import EvidenceFlowState
from evidenceflow.storage.qdrant_client import EvidenceQdrantClient


def test_phase5_config_defaults_and_legacy_dense_flag():
    s = Settings(_env_file=None)
    assert s.RETRIEVAL_MODE == "hybrid"
    assert s.ENABLE_RERANKER is True
    assert s.SPARSE_EMBEDDING_MODEL == "Qdrant/bm25"
    assert s.RERANKER_MODEL == "Xenova/ms-marco-MiniLM-L-6-v2"
    assert s.RETRIEVAL_SCORE_THRESHOLD == 0.35
    assert s.RETRIEVAL_DENSE_SCORE_THRESHOLD == 0.60
    assert s.RETRIEVAL_TRIM_TAIL is False


def test_legacy_dense_mode_preserves_search_and_cutoff():
    fake_qdrant = MagicMock()
    fake_qdrant.search.return_value = [
        {
            "chunk_id": "pg16-runtime-config-resource-shared-buffers",
            "title": "shared_buffers (integer)",
            "content": "Parameter: shared_buffers (integer)\nThe default is typically 128 megabytes (128MB).",
            "score": 0.72,
            "version": "16",
        }
    ]
    fake_bm25 = MagicMock()
    fake_bm25.search.return_value = []
    fake_bm25.has_corpus_vocabulary.return_value = False

    legacy_settings = SimpleNamespace(
        RETRIEVAL_LIMIT=5,
        RETRIEVAL_MODE="dense",
        RETRIEVAL_DENSE_SCORE_THRESHOLD=0.60,
        RETRIEVAL_SCORE_THRESHOLD=0.35,
    )
    with (
        patch("evidenceflow.graph.nodes.retriever.get_settings", return_value=legacy_settings),
        patch("evidenceflow.graph.nodes.retriever.get_evidence_qdrant_client", return_value=fake_qdrant),
        patch("evidenceflow.graph.nodes.retriever.get_bm25_index", return_value=fake_bm25),
    ):
        res = retriever_node(EvidenceFlowState(query="What is shared_buffers default?", target_version="16"))

    assert res["is_abstained"] is False
    fake_qdrant.search.assert_called()
    fake_qdrant.hybrid_search.assert_not_called()


def test_hybrid_mode_reranks_exact_boundary_and_filters_tail_noise():
    class _HybridFakeClient:
        def hybrid_search(self, query: str, version: str = "16", limit: int = 10, prefetch_limit: int = 20):
            return [
                {
                    "chunk_id": "pg16-runtime-config-replication-max-slot-wal-keep-size",
                    "title": "max_slot_wal_keep_size (integer)",
                    "content": "Parameter: max_slot_wal_keep_size (integer)\nThe default is -1.",
                    "score": 0.50,
                    "version": version,
                },
                {
                    "chunk_id": "pg16-runtime-config-replication-wal-keep-size",
                    "title": "wal_keep_size (integer)",
                    "content": "Parameter: wal_keep_size (integer)\nThe default is 0.",
                    "score": 0.33,
                    "version": version,
                },
                {
                    "chunk_id": "pg16-runtime-config-logging-log-destination",
                    "title": "log_destination (string)",
                    "content": "Parameter: log_destination (string)\nUnrelated noisy tail chunk.",
                    "score": 0.16,
                    "version": version,
                },
            ]

    fake_bm25 = MagicMock()
    fake_bm25.has_corpus_vocabulary.return_value = False

    hybrid_settings = SimpleNamespace(
        RETRIEVAL_LIMIT=5,
        RETRIEVAL_MODE="hybrid",
        ENABLE_RERANKER=True,
        HYBRID_PREFETCH_LIMIT=20,
        RETRIEVAL_SCORE_THRESHOLD=0.35,
        RETRIEVAL_TRIM_TAIL=True,
    )

    def _fake_rerank(_q, passages):
        scores = {
            "pg16-runtime-config-replication-max-slot-wal-keep-size": 0.91,
            "pg16-runtime-config-replication-wal-keep-size": 0.88,
            "pg16-runtime-config-logging-log-destination": 0.11,
        }
        out = [{**p, "rerank_score": scores[p["chunk_id"]]} for p in passages]
        out.sort(key=lambda x: x["rerank_score"], reverse=True)
        return out

    with (
        patch("evidenceflow.graph.nodes.retriever.get_settings", return_value=hybrid_settings),
        patch("evidenceflow.graph.nodes.retriever.get_evidence_qdrant_client", return_value=_HybridFakeClient()),
        patch("evidenceflow.graph.nodes.retriever.get_bm25_index", return_value=fake_bm25),
        patch("evidenceflow.graph.nodes.retriever.rerank_passages", side_effect=_fake_rerank),
    ):
        res = retriever_node(EvidenceFlowState(query="What is the default of wal_keep_size?", target_version="16"))

    assert res["is_abstained"] is False
    cids = [p["chunk_id"] for p in res["retrieved_passages"]]
    # wal_keep_size promotes above max_slot_wal_keep_size without substring collision,
    # and sub-threshold tail noise (log-destination at 0.11 < 0.35) is filtered out.
    assert cids[0] == "pg16-runtime-config-replication-wal-keep-size"
    assert "pg16-runtime-config-logging-log-destination" not in cids


def test_precomputed_hybrid_bundle_export_import_and_schema_fallback(monkeypatch, tmp_path):
    fake_chunks = tmp_path / "chunks.jsonl"
    records = [
        {"id": "pg16-c1", "version": "16", "doc_name": "runtime.html", "content": "shared_buffers 128MB", "sha256": "h1"},
        {"id": "pg16-c2", "version": "16", "doc_name": "runtime.html", "content": "work_mem 4MB", "sha256": "h2"},
    ]
    fake_chunks.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    vectors_path = tmp_path / "chunks_fastembed_vectors.npz"

    monkeypatch.setattr(index_qdrant, "get_embeddings", lambda texts: [[0.1] * 384 for _ in texts])
    monkeypatch.setattr(index_qdrant, "get_sparse_embeddings", lambda texts: [([1, 7], [1.5, 0.8]) for _ in texts])
    index_qdrant.export_precomputed_embeddings(input_file=fake_chunks, output_file=vectors_path)
    assert vectors_path.exists()

    upserted = []

    class FakeClient:
        def upsert(self, collection_name, points):
            upserted.extend(points)

        def get_collection(self, _name):
            return SimpleNamespace(points_count=len(upserted))

    monkeypatch.setattr(index_qdrant, "init_collection", lambda recreate=False: "evidenceflow_passages_fastembed")
    monkeypatch.setattr(index_qdrant, "get_qdrant_client", lambda: FakeClient())
    monkeypatch.setattr(index_qdrant, "get_embeddings", lambda _t: (_ for _ in ()).throw(AssertionError("Should not live-embed!")))
    monkeypatch.setattr(index_qdrant, "get_sparse_embeddings", lambda _t: (_ for _ in ()).throw(AssertionError("Should not live-sparse!")))

    count = index_qdrant.index_from_precomputed(input_file=fake_chunks, vectors_file=vectors_path, batch_size=2)
    assert count == 2
    assert len(upserted) == 2
    assert "dense" in upserted[0].vector and "sparse" in upserted[0].vector

    # Legacy single-vector collection schema must trigger needs_index=True in bootstrap
    legacy_client = SimpleNamespace(
        collection_exists=lambda _name: True,
        get_collection=lambda _name: SimpleNamespace(
            points_count=1581,
            config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=384), sparse_vectors=None)),
        ),
    )
    needs, pts = bootstrap._qdrant_needs_indexing(legacy_client, "evidenceflow_passages_fastembed", expected_count=1581)
    assert needs is True and pts == 1581


def test_live_qdrant_hybrid_search_returns_scored_candidates():
    client = EvidenceQdrantClient()
    results = client.hybrid_search("What percentage of a table triggers automatic analyze?", version="16", limit=5)
    assert results
    assert any("autovacuum-analyze-scale-factor" in r["chunk_id"] for r in results)


def test_cache_keys_scope_retrieval_mode_threshold_and_reranker():
    q = "What is the default value of work_mem?"
    base_scope = generate_scope_key(
        q, "16", retrieval_mode="hybrid", score_threshold=0.35, reranker_model="Xenova/ms-marco-MiniLM-L-6-v2"
    )
    assert base_scope != generate_scope_key(
        q, "16", retrieval_mode="dense", score_threshold=0.35, reranker_model="Xenova/ms-marco-MiniLM-L-6-v2"
    )
    assert base_scope != generate_scope_key(
        q, "16", retrieval_mode="hybrid", score_threshold=0.60, reranker_model="Xenova/ms-marco-MiniLM-L-6-v2"
    )
    assert base_scope != generate_scope_key(
        q, "16", retrieval_mode="hybrid", score_threshold=0.35, reranker_model="BAAI/bge-reranker-base"
    )
    assert base_scope != generate_scope_key(
        q, "16", retrieval_mode="hybrid", score_threshold=0.35, reranker_model="Xenova/ms-marco-MiniLM-L-6-v2", retrieval_trim_tail=True
    )

    base_ret = generate_retrieval_key(
        q, "16", top_k=5, retrieval_mode="hybrid", score_threshold=0.35, reranker_model="Xenova/ms-marco-MiniLM-L-6-v2"
    )
    assert base_ret != generate_retrieval_key(
        q, "16", top_k=5, retrieval_mode="dense", score_threshold=0.35, reranker_model="Xenova/ms-marco-MiniLM-L-6-v2"
    )
    assert base_ret != generate_retrieval_key(
        q, "16", top_k=5, retrieval_mode="hybrid", score_threshold=0.50, reranker_model="Xenova/ms-marco-MiniLM-L-6-v2"
    )
    assert base_ret != generate_retrieval_key(
        q, "16", top_k=5, retrieval_mode="hybrid", score_threshold=0.35, reranker_model="Xenova/ms-marco-MiniLM-L-6-v2", retrieval_trim_tail=True
    )


def test_cached_dense_result_never_served_in_hybrid_mode_and_flushes_legacy(monkeypatch):
    import uuid

    settings = get_settings()
    redis_client = create_redis_client(settings.REDIS_URL, require_redis=True)
    prefix = f"evidenceflow:test:mode_iso:{uuid.uuid4().hex[:8]}"

    # Simulate legacy v2 keys in Redis before upgrade (no cache_schema_version key)
    legacy_key = f"{prefix}:l1_exact"
    redis_client.hset(legacy_key, "stale-v2-entry", "{}")

    cm = ScopedCacheManager(redis_client=redis_client, key_prefix=prefix)
    # Upgrade flush must have deleted legacy v2/v3 hash and stamped v4 schema marker
    assert redis_client.get(f"{prefix}:cache_schema_version") == "v4"
    assert redis_client.exists(legacy_key) == 0

    set_cache_manager(cm)
    query = "What is the default value of shared_buffers in PostgreSQL 16?"
    try:
        # 1. Populate cache under RETRIEVAL_MODE="dense"
        monkeypatch.setattr(settings, "RETRIEVAL_MODE", "dense")
        r_dense_1 = run_pipeline(
            query=query, version="16", thread_id=f"{prefix}-d1", use_postgres_checkpointer=False, enable_cache=True, enable_memory=False
        )
        assert not r_dense_1.cache_hit and not r_dense_1.is_abstained

        # Confirm dense mode warm-hits its own cached entry
        r_dense_2 = run_pipeline(
            query=query, version="16", thread_id=f"{prefix}-d2", use_postgres_checkpointer=False, enable_cache=True, enable_memory=False
        )
        assert r_dense_2.cache_hit is True

        # 2. Switch to RETRIEVAL_MODE="hybrid": MUST NOT serve the cached dense answer
        monkeypatch.setattr(settings, "RETRIEVAL_MODE", "hybrid")
        r_hybrid_1 = run_pipeline(
            query=query, version="16", thread_id=f"{prefix}-h1", use_postgres_checkpointer=False, enable_cache=True, enable_memory=False
        )
        assert r_hybrid_1.cache_hit is False, "Cached RETRIEVAL_MODE=dense answer leaked into RETRIEVAL_MODE=hybrid!"
        assert not r_hybrid_1.is_abstained

        # Second call in hybrid mode warms and hits hybrid cache
        r_hybrid_2 = run_pipeline(
            query=query, version="16", thread_id=f"{prefix}-h2", use_postgres_checkpointer=False, enable_cache=True, enable_memory=False
        )
        assert r_hybrid_2.cache_hit is True
    finally:
        set_cache_manager(None)
        keys = list(redis_client.scan_iter(match=f"{prefix}:*"))
        if keys:
            redis_client.delete(*keys)


def test_cached_trim_tail_never_served_across_trim_settings_and_flushes_v3(monkeypatch):
    import uuid

    settings = get_settings()
    redis_client = create_redis_client(settings.REDIS_URL, require_redis=True)
    prefix = f"evidenceflow:test:trim_iso:{uuid.uuid4().hex[:8]}"

    # Simulate legacy v3 entries in Redis before upgrade to v4
    legacy_key = f"{prefix}:l1_exact"
    redis_client.hset(legacy_key, "stale-v3-entry", "{}")
    redis_client.set(f"{prefix}:cache_schema_version", "v3")

    cm = ScopedCacheManager(redis_client=redis_client, key_prefix=prefix)
    assert redis_client.get(f"{prefix}:cache_schema_version") == "v4"
    assert redis_client.exists(legacy_key) == 0

    set_cache_manager(cm)
    query = "What is the default value of work_mem in PostgreSQL 16?"
    try:
        # 1. Populate cache under RETRIEVAL_TRIM_TAIL=True
        monkeypatch.setattr(settings, "RETRIEVAL_MODE", "hybrid")
        monkeypatch.setattr(settings, "RETRIEVAL_TRIM_TAIL", True)
        r_trim_1 = run_pipeline(
            query=query, version="16", thread_id=f"{prefix}-t1", use_postgres_checkpointer=False, enable_cache=True, enable_memory=False
        )
        assert not r_trim_1.cache_hit and not r_trim_1.is_abstained

        r_trim_2 = run_pipeline(
            query=query, version="16", thread_id=f"{prefix}-t2", use_postgres_checkpointer=False, enable_cache=True, enable_memory=False
        )
        assert r_trim_2.cache_hit is True

        # 2. Switch to RETRIEVAL_TRIM_TAIL=False: MUST NOT serve the cached trim=True answer
        monkeypatch.setattr(settings, "RETRIEVAL_TRIM_TAIL", False)
        r_notrim_1 = run_pipeline(
            query=query, version="16", thread_id=f"{prefix}-nt1", use_postgres_checkpointer=False, enable_cache=True, enable_memory=False
        )
        assert r_notrim_1.cache_hit is False, "Cached RETRIEVAL_TRIM_TAIL=True answer leaked into RETRIEVAL_TRIM_TAIL=False!"
        assert not r_notrim_1.is_abstained

        r_notrim_2 = run_pipeline(
            query=query, version="16", thread_id=f"{prefix}-nt2", use_postgres_checkpointer=False, enable_cache=True, enable_memory=False
        )
        assert r_notrim_2.cache_hit is True
    finally:
        set_cache_manager(None)
        keys = list(redis_client.scan_iter(match=f"{prefix}:*"))
        if keys:
            redis_client.delete(*keys)


def test_fast_skip_reranker_keeps_lexical_safety_guards():
    class _SkipFakeHybrid:
        def hybrid_search(self, query: str, version: str = "16", limit: int = 10, prefetch_limit: int = 20):
            return [
                {
                    "chunk_id": "pg16-runtime-config-resource-shared-buffers",
                    "title": "shared_buffers (integer)",
                    "content": "Parameter: shared_buffers (integer)\nThe default is typically 128MB.",
                    "score": 1.0,
                    "version": version,
                },
                {
                    "chunk_id": "pg16-runtime-config-resource-work-mem",
                    "title": "work_mem (integer)",
                    "content": "Parameter: work_mem (integer)\nDefault 4MB.",
                    "score": 0.25,
                    "version": version,
                },
            ]

    class _FakeBM25:
        def has_corpus_vocabulary(self, _v: str = "16") -> bool:
            return True

        def is_term_or_stem_in_corpus(self, term: str, _v: str = "16") -> bool:
            return "quantum" not in term.lower()

        def suggest_setting_name(self, _term: str):
            return None

    fake_bm25 = _FakeBM25()

    fast_settings = SimpleNamespace(
        RETRIEVAL_LIMIT=5,
        RETRIEVAL_MODE="hybrid",
        ENABLE_RERANKER=True,
        HYBRID_PREFETCH_LIMIT=20,
        RERANKER_CANDIDATE_POOL=6,
        RERANKER_SKIP_MARGIN=0.15,
        RERANKER_SKIP_MIN_SCORE=0.65,
        RETRIEVAL_SCORE_THRESHOLD=0.35,
    )

    with (
        patch("evidenceflow.graph.nodes.retriever.get_settings", return_value=fast_settings),
        patch("evidenceflow.graph.nodes.retriever.get_evidence_qdrant_client", return_value=_SkipFakeHybrid()),
        patch("evidenceflow.graph.nodes.retriever.get_bm25_index", return_value=fake_bm25),
        patch(
            "evidenceflow.graph.nodes.retriever.rerank_passages",
            side_effect=AssertionError("Cross-encoder should be skipped when top1 - top2 >= 0.15 and top1 >= 0.65"),
        ),
    ):
        ok_res = retriever_node(EvidenceFlowState(query="What is shared_buffers default?", target_version="16"))
        assert ok_res["is_abstained"] is False
        assert ok_res["audit_trail"][-1]["reranker_used"] is False

        # Safety check must STILL reject unknown modifier 'quantum' even when reranker is skipped
        bad_res = retriever_node(EvidenceFlowState(query="How does shared_buffers enable quantum caching?", target_version="16"))
        assert bad_res["is_abstained"] is True
        assert bad_res["abstention_code"] == "MISSING_KEYWORD"
