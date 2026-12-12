"""
test_audit_recovery.py: Tests for durable finalization policies, idempotency replay,
monotonic step allocation, stage timing safety, and token/cost accounting.
"""

from evidenceflow.observability.metrics import (
    ModelUsageRecord,
    PricingSchedule,
    StageTimingRecord,
    compute_usage_cost,
    summarize_state_observability,
    summarize_trace_metrics,
    timed,
)
from evidenceflow.storage.finalize import (
    InMemoryFinalizationBackend,
    finalize_turn_execution,
)


def test_finalize_turn_idempotency_and_fail_closed_policy():
    backend = InMemoryFinalizationBackend()
    first = finalize_turn_execution(
        execution_id="exec-1",
        idempotency_key="idem-1",
        thread_id="thread-1",
        turn_id="turn-1",
        turn_number=1,
        target_version="16",
        query="What is work_mem?",
        draft_answer="4MB [^pg16-wm].",
        is_abstained=False,
        abstention_code=None,
        abstention_reason=None,
        response_payload={"answer": "4MB [^pg16-wm]."},
        backend=backend,
        policy="fail_closed",
    )
    assert first.delivered is True
    assert first.status == "COMMITTED"
    assert len(backend.turns) == 1

    # Replay with same idempotency_key must not create a second turn
    replay = finalize_turn_execution(
        execution_id="exec-1-retry",
        idempotency_key="idem-1",
        thread_id="thread-1",
        turn_id="turn-1",
        turn_number=1,
        target_version="16",
        query="What is work_mem?",
        draft_answer="4MB [^pg16-wm].",
        is_abstained=False,
        abstention_code=None,
        abstention_reason=None,
        response_payload={"answer": "4MB [^pg16-wm]."},
        backend=backend,
        policy="fail_closed",
    )
    assert replay.delivered is True
    assert replay.replayed is True
    assert replay.status == "REPLAYED"
    assert len(backend.turns) == 1

    # DB failure under fail_closed must never report delivered=True
    failing_backend = InMemoryFinalizationBackend(fail_on_commit=True)
    failed = finalize_turn_execution(
        execution_id="exec-2",
        idempotency_key="idem-2",
        thread_id="thread-1",
        turn_id="turn-2",
        turn_number=2,
        target_version="16",
        query="What is work_mem?",
        draft_answer="4MB [^pg16-wm].",
        is_abstained=False,
        abstention_code=None,
        abstention_reason=None,
        response_payload={"answer": "4MB [^pg16-wm]."},
        backend=failing_backend,
        policy="fail_closed",
    )
    assert failed.delivered is False
    assert failed.status == "DURABILITY_FAILED"
    assert failed.response_payload == {}


def test_timed_helper_preserves_original_errors_and_ignores_recorder_failure():
    recorded = []

    def broken_recorder(stage, status, ms):
        recorded.append((stage, status, ms))
        raise RuntimeError("metrics sink down")

    try:
        with timed("verifier", broken_recorder):
            raise ValueError("actual pipeline error")
    except ValueError as exc:
        assert str(exc) == "actual pipeline error"

    assert len(recorded) == 1
    assert recorded[0][0] == "verifier"
    assert recorded[0][1] == "error"
    assert recorded[0][2] >= 0.0


def test_usage_cost_never_defaults_unknown_tokens_to_zero():
    pricing = PricingSchedule(
        pricing_revision="2026-12",
        input_usd_per_1m=0.10,
        output_usd_per_1m=0.40,
    )
    known = compute_usage_cost(
        ModelUsageRecord(
            trace_id="t1",
            node="answer_writer",
            provider="google",
            model="gemini-3.5-flash-lite",
            input_tokens=1000,
            output_tokens=200,
            latency_ms=120.0,
            usage_source="provider",
        ),
        pricing,
    )
    assert known.estimated_cost_usd is not None and known.estimated_cost_usd > 0.0

    unknown = compute_usage_cost(
        ModelUsageRecord(
            trace_id="t2",
            node="judge",
            provider="google",
            model="gemini-3.5-flash-lite",
            input_tokens=None,
            output_tokens=None,
            latency_ms=150.0,
            usage_source="unknown",
        ),
        pricing,
    )
    assert unknown.estimated_cost_usd is None

    summary = summarize_trace_metrics(
        [known, unknown],
        [StageTimingRecord(stage="verifier", status="ok", latency_ms=2.5)],
        useful_correct_answers=1,
    )
    assert summary["unknown_usage_calls"] == 1
    assert summary["total_cost_complete_usd"] is None
    assert summary["cost_per_useful_answer_usd"] is None


def test_summarize_state_observability_from_audit_trail():
    pricing = PricingSchedule(
        pricing_revision="2026-12",
        input_usd_per_1m=0.10,
        output_usd_per_1m=0.40,
    )
    audit = [
        {"node": "planner", "latency_ms": 1.2},
        {
            "node": "answer_writer",
            "latency_ms": 420.5,
            "provider": "google",
            "model": "gemini-3.5-flash-lite",
            "usage_source": "provider",
            "prompt_tokens": 200,
            "candidate_tokens": 40,
            "retry_count": 0,
            "llm_status": "ok",
        },
        {
            "node": "judge",
            "latency_ms": 110.0,
            "provider": "google",
            "model": "gemini-3.5-flash-lite",
            "usage_source": "unknown",
            "retry_count": 0,
            "llm_status": "error",
        },
    ]
    summary = summarize_state_observability(audit, trace_id="tr-1", useful_correct_answers=1, pricing=pricing)
    assert summary["total_model_calls"] == 2
    assert summary["unknown_usage_calls"] == 1
    assert summary["total_cost_complete_usd"] is None
    assert set(summary["stage_quantiles_ms"].keys()) == {"planner", "answer_writer", "judge"}
