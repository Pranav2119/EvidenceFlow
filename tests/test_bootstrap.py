"""
test_bootstrap.py: Tests for Phase 3 idempotent startup bootstrapper.
"""

from pathlib import Path
from types import SimpleNamespace

from evidenceflow import bootstrap


def test_bootstrap_idempotent_skips_qdrant_when_nonempty(monkeypatch, tmp_path):
    """Running bootstrap twice succeeds and skips Qdrant corpus indexing once points exist."""
    calls = {"ensure_db": 0, "migrations": 0, "neo4j": 0, "index": 0}
    qdrant_state = {"exists": False, "points": 0}

    class FakeQdrantClient:
        def collection_exists(self, _name: str) -> bool:
            return qdrant_state["exists"]

        def get_collection(self, _name: str):
            return SimpleNamespace(points_count=qdrant_state["points"])

    fake_chunks = tmp_path / "chunks.jsonl"
    fake_chunks.write_text('{"chunk_id":"c1"}\n{"chunk_id":"c2"}\n', encoding="utf-8")
    fake_migrations = tmp_path / "migrations"
    fake_migrations.mkdir()

    monkeypatch.setattr(bootstrap, "ensure_database_exists", lambda _db: calls.__setitem__("ensure_db", calls["ensure_db"] + 1))
    monkeypatch.setattr(
        bootstrap,
        "run_migrations",
        lambda **_kw: calls.__setitem__("migrations", calls["migrations"] + 1) or ["001.sql"],
    )
    monkeypatch.setattr(bootstrap, "init_neo4j_schema", lambda: calls.__setitem__("neo4j", calls["neo4j"] + 1))
    monkeypatch.setattr(bootstrap, "get_qdrant_client", lambda: FakeQdrantClient())

    def fake_index_chunks(**_kw):
        calls["index"] += 1
        qdrant_state["exists"] = True
        qdrant_state["points"] = 2

    monkeypatch.setattr(bootstrap, "index_from_precomputed", lambda **_kw: None)
    monkeypatch.setattr(bootstrap, "index_chunks", fake_index_chunks)

    # First run: Qdrant is empty -> indexes corpus once
    first = bootstrap.bootstrap_dependencies(
        migrations_dir=fake_migrations,
        chunks_file=fake_chunks,
        retries=1,
        retry_delay_seconds=0.0,
    )
    assert first["qdrant_indexed"] is True
    assert first["qdrant_points"] == 2
    assert calls == {"ensure_db": 1, "migrations": 1, "neo4j": 1, "index": 1}

    # Partial interrupted state (1 < 2) resumes cleanly instead of skipping
    qdrant_state["points"] = 1
    resumed = bootstrap.bootstrap_dependencies(
        migrations_dir=fake_migrations,
        chunks_file=fake_chunks,
        retries=1,
        retry_delay_seconds=0.0,
    )
    assert resumed["qdrant_indexed"] is True
    assert resumed["qdrant_points"] == 2
    assert calls["index"] == 2

    # Subsequent run with complete index: Postgres/Neo4j re-run idempotently, Qdrant skipped
    second = bootstrap.bootstrap_dependencies(
        migrations_dir=fake_migrations,
        chunks_file=fake_chunks,
        retries=1,
        retry_delay_seconds=0.0,
    )
    assert second["qdrant_indexed"] is False
    assert second["qdrant_points"] == 2
    assert calls == {"ensure_db": 3, "migrations": 3, "neo4j": 3, "index": 2}


def test_bootstrap_idempotent_against_live_databases():
    """Live re-run against running Postgres, Neo4j, and populated Qdrant succeeds without re-indexing."""
    result = bootstrap.bootstrap_dependencies(retries=2, retry_delay_seconds=0.5)
    assert result["neo4j_initialized"] is True
    assert len(result["postgres_migrations"]) >= 6
    assert result["qdrant_indexed"] is False
    assert result["qdrant_points"] > 0


def test_bootstrap_uses_precomputed_vectors_and_falls_back_on_mismatch(monkeypatch, tmp_path):
    """Uses verified pre-computed embeddings without live embedding, and falls back when missing/mismatched."""
    import json
    import numpy as np
    from evidenceflow.ingestion import index_qdrant

    fake_chunks = tmp_path / "chunks.jsonl"
    records = [
        {"id": "pg16-c1", "version": "16", "doc_name": "runtime.html", "content": "shared_buffers 128MB", "sha256": "h1"},
        {"id": "pg16-c2", "version": "16", "doc_name": "runtime.html", "content": "work_mem 4MB", "sha256": "h2"},
    ]
    fake_chunks.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    vectors_path = tmp_path / "chunks_fastembed_vectors.npz"

    monkeypatch.setattr(index_qdrant, "get_embeddings", lambda texts: [[0.1] * 384 for _ in texts])
    index_qdrant.export_precomputed_embeddings(input_file=fake_chunks, output_file=vectors_path)
    assert vectors_path.exists()

    # Mismatched sha256 (tampered chunks.jsonl) must return None so caller falls back
    tampered = tmp_path / "chunks_tampered.jsonl"
    tampered.write_text(json.dumps({**records[0], "content": "changed"}) + "\n" + json.dumps(records[1]) + "\n", encoding="utf-8")
    assert index_qdrant.index_from_precomputed(input_file=tampered, vectors_file=vectors_path) is None

    # Missing file must return None
    assert index_qdrant.index_from_precomputed(input_file=fake_chunks, vectors_file=tmp_path / "missing.npz") is None

    # Matching file uploads via init_collection + client.upsert without calling get_embeddings
    upserted = []

    class FakeClient:
        def upsert(self, collection_name, points):
            upserted.extend(points)

        def get_collection(self, _name):
            return SimpleNamespace(points_count=len(upserted))

    monkeypatch.setattr(index_qdrant, "init_collection", lambda recreate=False: "evidenceflow_passages_fastembed")
    monkeypatch.setattr(index_qdrant, "get_qdrant_client", lambda: FakeClient())
    monkeypatch.setattr(index_qdrant, "get_embeddings", lambda _t: (_ for _ in ()).throw(AssertionError("Should not live-embed!")))

    count = index_qdrant.index_from_precomputed(input_file=fake_chunks, vectors_file=vectors_path, batch_size=1)
    assert count == 2
    assert len(upserted) == 2
    assert upserted[0].payload["chunk_id"] == "pg16-c1"


def test_warmup_runtime_models_warms_three_onnx_models_and_runs_dummy_query(monkeypatch):
    """Warmup loads dense, sparse, and cross-encoder models and runs one offline dummy query."""
    called = {"dense": 0, "sparse": 0, "rerank": 0, "pipeline": 0, "gemini_during_dummy": None}

    monkeypatch.setattr(
        "evidenceflow.storage.embeddings.get_embedding",
        lambda _t: called.__setitem__("dense", called["dense"] + 1) or [0.1] * 384,
    )
    monkeypatch.setattr(
        "evidenceflow.storage.embeddings.get_sparse_embedding",
        lambda _t: called.__setitem__("sparse", called["sparse"] + 1) or ([1, 2], [0.5, 0.5]),
    )
    monkeypatch.setattr(
        "evidenceflow.storage.embeddings.rerank_passages",
        lambda _q, passages: called.__setitem__("rerank", called["rerank"] + 1) or passages,
    )

    from evidenceflow.config import get_settings

    s = get_settings()
    monkeypatch.setattr(s, "GEMINI_API_KEY", "test-live-key")

    def _fake_pipeline(**kwargs):
        called["pipeline"] += 1
        called["gemini_during_dummy"] = s.GEMINI_API_KEY
        assert kwargs["enable_cache"] is False
        assert kwargs["enable_memory"] is False
        return SimpleNamespace(is_abstained=False)

    monkeypatch.setattr("evidenceflow.graph.workflow.run_pipeline", _fake_pipeline)

    info = bootstrap.warmup_runtime_models(run_dummy_query=True)
    assert called == {"dense": 1, "sparse": 1, "rerank": 1, "pipeline": 1, "gemini_during_dummy": ""}
    assert s.GEMINI_API_KEY == "test-live-key"
    assert info["dense_dim"] == 384
    assert info["sparse_nnz"] == 2
    assert info["reranked_count"] == 2
    assert info["dummy_query_ran"] is True
    assert info["dummy_query_answered"] is True
