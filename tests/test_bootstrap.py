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
