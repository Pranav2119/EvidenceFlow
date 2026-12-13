"""
test_hybrid_retrieval_phase5.py: Tests for Phase 5 Qdrant native hybrid retrieval,
cross-encoder reranking, calibrated cutoff, legacy flag fallback, and pre-computed sparse+dense bundle.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from evidenceflow import bootstrap
from evidenceflow.config import Settings
from evidenceflow.graph.nodes.retriever import retriever_node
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
