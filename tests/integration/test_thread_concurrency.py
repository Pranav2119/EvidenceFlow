"""
test_thread_concurrency.py: Concurrency tests for atomic step_ledger allocation,
parallel cache/context thread isolation, and load runner quantiles.
"""

from concurrent.futures import ThreadPoolExecutor
import threading
from unittest.mock import MagicMock, patch

from evidenceflow.eval.load import WorkloadItem, build_default_mixed_workload, run_concurrent_workload, run_mixed_pipeline_load_benchmark
from evidenceflow.graph.context import ConversationContext, resolve_conversation_context
from evidenceflow.storage.ledger import record_step


def test_concurrent_record_step_allocates_monotonic_unique_steps():
    """
    Simulates concurrent callers on the same thread_id with step_number=None,
    verifying advisory lock serialization yields strictly monotonic unique steps.
    """
    pg_lock = threading.Lock()
    stored_steps = []

    class FakeCursor:
        def __init__(self):
            self._locked = False
            self._next = 1

        def __enter__(self):
            return self

        def __exit__(self, *args):
            if self._locked:
                pg_lock.release()
                self._locked = False

        def execute(self, sql, params=None):
            if "pg_advisory_xact_lock" in sql:
                pg_lock.acquire()
                self._locked = True
            elif "COALESCE(MAX(step_number), 0) + 1" in sql:
                tid = params[0]
                max_s = max((s["step_number"] for s in stored_steps if s["thread_id"] == tid), default=0)
                self._next = max_s + 1
            elif "INSERT INTO step_ledger" in sql:
                stored_steps.append({"thread_id": params[2], "step_number": params[3]})

        def fetchone(self):
            return {"next_step": self._next}

    class FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def transaction(self):
            return self

        def cursor(self):
            return FakeCursor()

    fake_pool = MagicMock()
    fake_pool.connection.side_effect = lambda: FakeConn()

    with patch("evidenceflow.storage.ledger.get_connection_pool", return_value=fake_pool):
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(
                pool.map(
                    lambda i: record_step(
                        turn_id=f"turn-{i}",
                        thread_id="shared-thread",
                        step_number=None,
                        node="verifier",
                        action="check",
                        status="success",
                        decided_by="rule",
                        latency_ms=1.0,
                    ),
                    range(16),
                )
            )

    nums = sorted(s["step_number"] for s in stored_steps)
    assert nums == list(range(1, 17))


def test_concurrent_load_runner_and_thread_context_isolation():
    known = {"work_mem", "shared_buffers"}

    def _handle(item: WorkloadItem):
        tid = "t-a" if "work_mem" in item.query else "t-b"
        ctx = resolve_conversation_context(ConversationContext(thread_id=tid), item.query, known)
        assert ctx.thread_id == tid
        return {"ok": True, "route": item.route}

    items = [
        WorkloadItem(query=f"What is work_mem in PG16? #{i}", route="structured")
        if i % 2 == 0
        else WorkloadItem(query=f"What is shared_buffers in PG15? #{i}", route="answered")
        for i in range(20)
    ]
    report = run_concurrent_workload(items, _handle, concurrency=5)
    assert report["total_requests"] == 20
    assert report["error_rate"] == 0.0
    assert "structured" in report["routes"] and "answered" in report["routes"]
    assert report["routes"]["structured"]["p95_ms"] >= report["routes"]["structured"]["p50_ms"]


def test_mixed_pipeline_load_benchmark_mocked_reports_routes_and_stages():
    from types import SimpleNamespace

    items = build_default_mixed_workload(repeats=1)
    assert len(items) == 6

    def fake_run_pipeline(**kwargs):
        q = kwargs["query"].lower()
        if "fake doc" in q or "mongodb" in q:
            return SimpleNamespace(
                is_abstained=True,
                cache_hit=False,
                route_source=None,
                audit_trail=[{"node": "input_guardrail", "latency_ms": 1.1}],
            )
        if "compare" in q:
            return SimpleNamespace(
                is_abstained=False,
                cache_hit=False,
                route_source="compare",
                audit_trail=[{"node": "structured_router", "latency_ms": 4.5}],
            )
        return SimpleNamespace(
            is_abstained=False,
            cache_hit=False,
            route_source="structured",
            audit_trail=[{"node": "structured_router", "latency_ms": 2.5}],
        )

    with patch("evidenceflow.graph.workflow.run_pipeline", side_effect=fake_run_pipeline):
        report = run_mixed_pipeline_load_benchmark(concurrencies=[1, 2], repeats=1, gemini_enabled=False)

    assert len(report["runs"]) == 2
    assert all(r["error_rate"] == 0.0 for r in report["runs"])
    assert "structured" in report["runs"][0]["routes"]
    assert "structured_router" in report["runs"][0]["stage_quantiles_ms"]
