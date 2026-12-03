"""Unit tests for step_ledger advisory locking and production role isolation."""

from unittest.mock import MagicMock, patch
import pytest

from evidenceflow.storage import ledger


def test_record_step_uses_advisory_lock_when_step_number_is_none():
    """record_step with step_number=None must acquire pg_advisory_xact_lock and allocate max+1 atomically."""
    executed_queries = []

    mock_cur = MagicMock()
    mock_cur.fetchone.return_value = {"next_step": 4}

    def capture_execute(sql, params=None):
        executed_queries.append((" ".join(sql.split()), params))

    mock_cur.execute.side_effect = capture_execute

    mock_conn = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cur
    mock_conn.transaction.return_value.__enter__.return_value = None

    mock_pool = MagicMock()
    mock_pool.connection.return_value.__enter__.return_value = mock_conn

    with patch("evidenceflow.storage.ledger.get_connection_pool", return_value=mock_pool):
        step_id = ledger.record_step(
            turn_id="turn-1",
            thread_id="thread-abc",
            step_number=None,
            node="planner",
            action="planned",
            status="success",
            decided_by="rule",
            latency_ms=3.5,
            min_step_number=2,
        )

    assert isinstance(step_id, str) and step_id
    assert "pg_advisory_xact_lock" in executed_queries[0][0]
    assert executed_queries[0][1] == ("thread-abc",)
    assert "MAX(step_number)" in executed_queries[1][0]
    assert executed_queries[2][1][3] == 4  # resolved_step = max(2, 4)


def test_get_connection_pool_refuses_owner_fallback_in_production(monkeypatch):
    """In production, app-role connection failures must raise instead of silently elevating to owner role."""
    ledger.close_connection_pool()
    monkeypatch.setenv("APP_ENV", "production")

    with (
        patch("evidenceflow.storage.ledger.get_postgres_connection_string", return_value="postgresql://app"),
        patch("evidenceflow.storage.ledger.ConnectionPool", side_effect=RuntimeError("app role failed")),
    ):
        with pytest.raises(RuntimeError, match="app role failed"):
            ledger.get_connection_pool(use_app_role=True)
