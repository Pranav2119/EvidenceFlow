"""
test_llm_resilience.py: Phase 1 tests for Gemini timeouts, retries with exponential backoff,
and shared circuit breaker across answer_writer, contradiction_analyst, and l2_judge.
"""

from types import SimpleNamespace
import time
from unittest.mock import MagicMock, patch
import httpx
import pytest

from evidenceflow.config import get_settings
from evidenceflow.graph.nodes.answer_writer import answer_writer_node
from evidenceflow.graph.nodes.contradiction import contradiction_analyst_node
from evidenceflow.graph.nodes.judge import l2_judge_node
from evidenceflow.llm_resilience import (
    CircuitBreaker,
    create_gemini_client,
    get_gemini_circuit_breaker,
    invoke_gemini_with_resilience,
    reset_gemini_circuit_breaker,
)
from evidenceflow.state import Citation, EvidenceFlowState


@pytest.fixture(autouse=True)
def _clean_breaker():
    reset_gemini_circuit_breaker()
    yield
    reset_gemini_circuit_breaker()


def test_create_gemini_client_configures_http_timeout_ms():
    with patch("google.genai.Client") as mock_client_cls:
        create_gemini_client("test-key-1234567890", timeout_seconds=12.5)
    mock_client_cls.assert_called_once()
    kwargs = mock_client_cls.call_args.kwargs
    assert kwargs["api_key"] == "test-key-1234567890"
    assert kwargs["http_options"].timeout == 12500


def test_invoke_gemini_with_resilience_enforces_hard_timeout():
    def slow_call(*args, **kwargs):
        time.sleep(0.5)
        return MagicMock(text="too late")

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = slow_call

    t0 = time.perf_counter()
    res = invoke_gemini_with_resilience(
        client=mock_client,
        model="gemini-3.5-flash-lite",
        contents="hello",
        breaker=CircuitBreaker(failure_threshold=5, cooldown_seconds=10.0),
        timeout_seconds=0.05,
        max_retries=0,
        backoff_seconds=0.0,
    )
    elapsed = time.perf_counter() - t0

    assert res.ok is False
    assert res.timed_out is True
    assert res.attempts == 1
    assert elapsed < 0.35


def test_answer_writer_timeout_falls_back_to_deterministic(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "AIzaSyFakeKeyForTimeoutTest12345")
    monkeypatch.setattr(settings, "LLM_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(settings, "LLM_MAX_RETRIES", 0)

    def hang(*args, **kwargs):
        time.sleep(0.4)
        return MagicMock(text="late")

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = hang

    state = EvidenceFlowState(
        query="What is the default of synth_timeout_knob in PostgreSQL 16?",
        target_version="16",
        retrieved_passages=[{
            "chunk_id": "pg16-synth-timeout-knob",
            "doc_name": "runtime-config-client.html",
            "section": "Client Defaults",
            "title": "synth_timeout_knob ( integer )",
            "content": "Parameter: synth_timeout_knob ( integer )\n\nThe default is 42.",
        }],
    )

    with (
        patch("evidenceflow.graph.nodes.answer_writer._get_writer_client", return_value=mock_client),
        patch("evidenceflow.memory.corpus_settings.get_corpus_settings", return_value={"synth_timeout_knob"}),
    ):
        res = answer_writer_node(state)

    assert res["synthesis_mode"] == "fallback"
    assert res["is_abstained"] is False
    assert "42" in res["draft_answer"]
    assert res["audit_trail"][-1]["llm_status"] == "error"


def test_contradiction_retries_with_backoff_and_succeeds(monkeypatch):
    sleep_calls = []
    monkeypatch.setattr(time, "sleep", lambda s: sleep_calls.append(s))

    fake_settings = SimpleNamespace(
        GEMINI_API_KEY="AIzaSyFakeKeyForContradictionRetry123",
        GEMINI_MODEL="gemini-3.5-flash-lite",
        LLM_TIMEOUT_SECONDS=5.0,
        LLM_MAX_RETRIES=2,
        LLM_RETRY_BACKOFF_SECONDS=1.5,
        LLM_CIRCUIT_BREAKER_THRESHOLD=3,
        LLM_CIRCUIT_BREAKER_COOLDOWN_SECONDS=30.0,
    )
    monkeypatch.setattr("evidenceflow.graph.nodes.contradiction.get_settings", lambda: fake_settings)

    mock_resp = MagicMock()
    mock_resp.text = '{"relationship_type": "SUPERSEDES", "reason": "Default changed from 20 to 0.", "subject_chunk_id": "pg16-c", "target_chunk_id": "pg14-c", "subject_version": "16", "target_version": "14"}'
    mock_resp.usage_metadata = None

    calls = 0

    def flaky(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise httpx.HTTPError("429 Too Many Requests")
        return mock_resp

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = flaky

    state = EvidenceFlowState(
        query="Compare dirty_param in Postgres 14 vs 16",
        target_version="16",
        retrieved_passages=[
            {"chunk_id": "pg14-c", "version": "14", "content": "Default is 20."},
            {"chunk_id": "pg16-c", "version": "16", "content": "Default is 0."},
        ],
    )

    with (
        patch("evidenceflow.graph.nodes.contradiction._get_contradiction_client", return_value=mock_client),
        patch("evidenceflow.graph.nodes.contradiction.record_passage_relationship", return_value=True),
    ):
        updates = contradiction_analyst_node(state)

    assert calls == 3
    assert sleep_calls == [1.5, 3.0]
    assert updates["contradiction_detected"] is True
    assert updates["audit_trail"][-1]["retry_count"] == 2
    assert updates["audit_trail"][-1]["llm_status"] == "ok"


def test_judge_retries_with_backoff_and_falls_back_on_exhaustion(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "LLM_TIMEOUT_SECONDS", 5.0)
    monkeypatch.setattr(settings, "LLM_MAX_RETRIES", 2)
    monkeypatch.setattr(settings, "LLM_RETRY_BACKOFF_SECONDS", 1.0)

    sleep_calls = []
    monkeypatch.setattr(time, "sleep", lambda s: sleep_calls.append(s))

    mock_resp = MagicMock()
    mock_resp.text = '{"verdict": "AFFIRMED", "score": 0.97, "reasoning": "Verified after retry."}'
    mock_resp.usage_metadata = None

    calls = 0

    def flaky_then_ok(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.HTTPError("503 Service Unavailable")
        return mock_resp

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = flaky_then_ok

    state = EvidenceFlowState(
        query="Compare vacuum_cost_page_dirty in Postgres 14 vs 16",
        target_version="16",
        prior_version="14",
        contradiction_detected=True,
        retrieved_passages=[
            {"chunk_id": "pg14-dirty", "content": "vacuum_cost_page_dirty is 20", "score": 0.8},
            {"chunk_id": "pg16-dirty", "content": "vacuum_cost_page_dirty is 0", "score": 0.8},
        ],
        draft_answer="In PG14 it is 20 [^pg14-dirty]. In PG16 it is 0 [^pg16-dirty].",
        citations=[
            Citation(chunk_id="pg14-dirty", doc_name="pg14", section="Resource", quote="20", is_verified=True),
            Citation(chunk_id="pg16-dirty", doc_name="pg16", section="Resource", quote="0", is_verified=True),
        ],
        l1_passed=True,
    )

    with patch("evidenceflow.graph.nodes.judge.get_gemini_judge_client", return_value=mock_client):
        updates = l2_judge_node(state)

    assert calls == 2
    assert sleep_calls == [1.0]
    assert updates["l2_passed"] is True
    assert updates["audit_trail"][-1]["retry_count"] == 1
    assert updates["audit_trail"][-1]["llm_status"] == "ok"

    # Now verify timeout/exhaustion falls back cleanly to deterministic judge
    mock_client.models.generate_content.side_effect = TimeoutError("timed out")
    sleep_calls.clear()
    with patch("evidenceflow.graph.nodes.judge.get_gemini_judge_client", return_value=mock_client):
        updates_fb = l2_judge_node(state)

    assert updates_fb["l2_passed"] is True
    assert updates_fb["audit_trail"][-1]["retry_count"] == 2
    assert updates_fb["audit_trail"][-1]["llm_status"] == "error"
    assert "Deterministic" in updates_fb["l2_reasoning"]


def test_non_retryable_client_error_does_not_retry(monkeypatch):
    sleep_calls = []
    monkeypatch.setattr(time, "sleep", lambda s: sleep_calls.append(s))

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = ValueError("400 Invalid argument")

    res = invoke_gemini_with_resilience(
        client=mock_client,
        model="gemini-3.5-flash-lite",
        contents="hello",
        breaker=CircuitBreaker(failure_threshold=3, cooldown_seconds=60.0),
        timeout_seconds=5.0,
        max_retries=2,
        backoff_seconds=1.0,
    )

    assert res.ok is False
    assert res.attempts == 1
    assert sleep_calls == []


def test_circuit_breaker_opens_short_circuits_and_recovers_after_cooldown():
    now = 100.0
    breaker = CircuitBreaker(failure_threshold=2, cooldown_seconds=30.0, clock=lambda: now)

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = RuntimeError("503 Service Unavailable")

    # 2 consecutive failed requests trip the breaker
    r1 = invoke_gemini_with_resilience(
        client=mock_client, model="m", contents="q", breaker=breaker, timeout_seconds=5.0, max_retries=0, backoff_seconds=0.0
    )
    assert r1.ok is False and r1.circuit_open is False
    assert breaker.state == "closed"

    r2 = invoke_gemini_with_resilience(
        client=mock_client, model="m", contents="q", breaker=breaker, timeout_seconds=5.0, max_retries=0, backoff_seconds=0.0
    )
    assert r2.ok is False and r2.circuit_open is False
    assert breaker.state == "open"
    assert mock_client.models.generate_content.call_count == 2

    # During cooldown: zero calls hit the API
    r3 = invoke_gemini_with_resilience(
        client=mock_client, model="m", contents="q", breaker=breaker, timeout_seconds=5.0, max_retries=0, backoff_seconds=0.0
    )
    assert r3.ok is False and r3.circuit_open is True and r3.attempts == 0
    assert mock_client.models.generate_content.call_count == 2

    # Advance past cooldown -> half-open probe fails -> reopens
    now += 31.0
    assert breaker.state == "half_open"
    r4 = invoke_gemini_with_resilience(
        client=mock_client, model="m", contents="q", breaker=breaker, timeout_seconds=5.0, max_retries=0, backoff_seconds=0.0
    )
    assert r4.ok is False and r4.attempts == 1
    assert breaker.state == "open"

    # Advance past second cooldown -> probe succeeds -> breaker closes
    now += 31.0
    mock_client.models.generate_content.side_effect = None
    mock_client.models.generate_content.return_value = MagicMock(text="ok")
    r5 = invoke_gemini_with_resilience(
        client=mock_client, model="m", contents="q", breaker=breaker, timeout_seconds=5.0, max_retries=0, backoff_seconds=0.0
    )
    assert r5.ok is True
    assert breaker.state == "closed"
    assert breaker.failure_count == 0


def test_open_circuit_breaker_bypasses_gemini_in_all_nodes(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "AIzaSyFakeKeyForCircuitTest123456")
    monkeypatch.setattr(settings, "LLM_MAX_RETRIES", 0)
    monkeypatch.setattr(settings, "LLM_CIRCUIT_BREAKER_THRESHOLD", 2)
    monkeypatch.setattr(settings, "LLM_CIRCUIT_BREAKER_COOLDOWN_SECONDS", 60.0)

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = TimeoutError("Gemini down")

    writer_state = EvidenceFlowState(
        query="What is the default of synth_cb_knob in PostgreSQL 16?",
        target_version="16",
        retrieved_passages=[{
            "chunk_id": "pg16-synth-cb-knob",
            "doc_name": "runtime-config.html",
            "section": "Resource",
            "title": "synth_cb_knob ( integer )",
            "content": "Parameter: synth_cb_knob ( integer )\n\nThe default is 64.",
        }],
    )

    with (
        patch("evidenceflow.graph.nodes.answer_writer._get_writer_client", return_value=mock_client),
        patch("evidenceflow.graph.nodes.contradiction._get_contradiction_client", return_value=mock_client),
        patch("evidenceflow.graph.nodes.judge.get_gemini_judge_client", return_value=mock_client),
        patch("evidenceflow.memory.corpus_settings.get_corpus_settings", return_value={"synth_cb_knob"}),
    ):
        # 2 failures open the shared circuit breaker
        answer_writer_node(writer_state)
        answer_writer_node(writer_state)
        assert get_gemini_circuit_breaker().state == "open"
        assert mock_client.models.generate_content.call_count == 2

        # Subsequent calls across answer_writer, contradiction, and judge go straight to fallback with 0 API calls
        res_aw = answer_writer_node(writer_state)
        assert res_aw["synthesis_mode"] == "fallback"
        assert "64" in res_aw["draft_answer"]
        assert res_aw["audit_trail"][-1]["circuit_breaker_open"] is True
        assert res_aw["audit_trail"][-1]["llm_status"] == "circuit_open"

        res_ca = contradiction_analyst_node(
            EvidenceFlowState(
                query="Compare synth_cb_knob in 14 vs 16",
                target_version="16",
                retrieved_passages=[
                    {"chunk_id": "pg14-cb", "version": "14", "content": "Parameter: synth_cb_knob\nThe default value is 32."},
                    {"chunk_id": "pg16-cb", "version": "16", "content": "Parameter: synth_cb_knob\nThe default value is 64."},
                ],
            )
        )
        assert res_ca["contradiction_detected"] is True
        assert res_ca["audit_trail"][-1]["circuit_breaker_open"] is True
        assert res_ca["audit_trail"][-1]["llm_status"] == "circuit_open"

        res_j = l2_judge_node(
            EvidenceFlowState(
                query="Compare synth_cb_knob in 14 vs 16",
                target_version="16",
                prior_version="14",
                contradiction_detected=True,
                retrieved_passages=[
                    {"chunk_id": "pg14-cb", "content": "synth_cb_knob default is 32"},
                    {"chunk_id": "pg16-cb", "content": "synth_cb_knob default is 64"},
                ],
                draft_answer="In PG14 it is 32 [^pg14-cb]. In PG16 it is 64 [^pg16-cb].",
                citations=[
                    Citation(chunk_id="pg14-cb", doc_name="d", section="s", quote="32", is_verified=True),
                    Citation(chunk_id="pg16-cb", doc_name="d", section="s", quote="64", is_verified=True),
                ],
                l1_passed=True,
            )
        )
        assert res_j["l2_passed"] is True
        assert res_j["audit_trail"][-1]["circuit_breaker_open"] is True
        assert res_j["audit_trail"][-1]["llm_status"] == "circuit_open"

        # Still only the 2 initial calls — zero extra calls while open
        assert mock_client.models.generate_content.call_count == 2


def test_full_pipeline_returns_correct_answer_on_gemini_503(monkeypatch):
    """Simulates a Gemini 503 outage and verifies the full pipeline still returns a grounded correct answer."""
    from evidenceflow.graph.workflow import run_pipeline

    settings = get_settings()
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "AIzaSyFakeKeyFor503PipelineTest123")
    monkeypatch.setattr(settings, "LLM_MAX_RETRIES", 1)
    monkeypatch.setattr(settings, "LLM_RETRY_BACKOFF_SECONDS", 0.0)

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = httpx.HTTPError("503 UNAVAILABLE")

    with patch("evidenceflow.graph.nodes.answer_writer._get_writer_client", return_value=mock_client):
        state = run_pipeline(
            query="What is the default of shared_buffers in Postgres 16?",
            version="16",
            enable_cache=False,
            enable_memory=False,
        )

    assert state.is_abstained is False
    assert state.l1_passed is True
    assert "128" in state.draft_answer
    assert any(c.is_verified for c in state.citations)
    aw_entry = next(e for e in state.audit_trail if e.get("node") == "answer_writer")
    assert aw_entry["synthesis_mode"] == "fallback"
    assert aw_entry["retry_count"] == 1
    assert aw_entry["llm_status"] == "error"


def test_demo_mode_timeout_and_retry_defaults_and_override(monkeypatch):
    from evidenceflow.config import Settings
    from evidenceflow.llm_resilience import get_effective_llm_max_retries, get_effective_llm_timeout

    non_demo = Settings(_env_file=None, DEMO_MODE=False)
    assert get_effective_llm_timeout(non_demo) == 30.0
    assert get_effective_llm_max_retries(non_demo) == 2

    demo = Settings(_env_file=None, DEMO_MODE=True)
    assert demo.DEMO_LLM_TIMEOUT_SECONDS == 20.0
    assert demo.DEMO_LLM_MAX_RETRIES == 1
    assert get_effective_llm_timeout(demo) == 20.0
    assert get_effective_llm_max_retries(demo) == 1

    # Overridable demo timeout & retry
    demo_override = Settings(_env_file=None, DEMO_MODE=True, DEMO_LLM_TIMEOUT_SECONDS=0.05, DEMO_LLM_MAX_RETRIES=1)
    assert get_effective_llm_timeout(demo_override) == 0.05
    assert get_effective_llm_max_retries(demo_override) == 1

    monkeypatch.setattr(time, "sleep", lambda _s: None)
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = httpx.ReadTimeout("timeout")

    res = invoke_gemini_with_resilience(
        client=mock_client,
        model="gemini-3.5-flash-lite",
        contents="hello",
        settings=demo_override,
        breaker=CircuitBreaker(failure_threshold=5, cooldown_seconds=10.0),
    )
    assert res.ok is False
    assert res.timed_out is True
    assert res.attempts == 2  # 1 initial + 1 demo retry
    assert res.retry_count == 1


def test_extract_gemini_token_usage_includes_thinking_tokens(caplog):
    import logging
    from evidenceflow.state import extract_gemini_token_usage

    mock_resp = MagicMock()
    mock_resp.text = "The default is 42 [^pg16-synth-tok]."
    mock_resp.usage_metadata = SimpleNamespace(
        prompt_token_count=310,
        candidates_token_count=18,
        thoughts_token_count=120,
        total_token_count=448,
    )
    usage = extract_gemini_token_usage(mock_resp)
    assert usage == {
        "prompt_tokens": 310,
        "candidate_tokens": 18,
        "thinking_tokens": 120,
        "total_tokens": 448,
    }

    settings = get_settings()
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = mock_resp

    state = EvidenceFlowState(
        query="What is the default of synth_tok in PostgreSQL 16?",
        target_version="16",
        retrieved_passages=[{
            "chunk_id": "pg16-synth-tok",
            "doc_name": "runtime-config-client.html",
            "section": "Client Defaults",
            "title": "synth_tok ( integer )",
            "content": "Parameter: synth_tok ( integer )\n\nThe default is 42.",
        }],
    )
    with (
        patch.object(settings, "GEMINI_API_KEY", "AIzaSyFakeKeyForTokenLogTest12345"),
        patch("evidenceflow.graph.nodes.answer_writer._get_writer_client", return_value=mock_client),
        caplog.at_level(logging.INFO, logger="evidenceflow.graph.nodes.answer_writer"),
    ):
        res = answer_writer_node(state)

    assert res["synthesis_mode"] == "llm"
    assert res["audit_trail"][-1]["thinking_tokens"] == 120
    assert res["audit_trail"][-1]["gemini_attempts"] == 1
    assert any(
        rec.getMessage() == "Gemini answer call completed"
        and getattr(rec, "input_tokens", None) == 310
        and getattr(rec, "output_tokens", None) == 18
        and getattr(rec, "thinking_tokens", None) == 120
        for rec in caplog.records
    )


def test_answer_writer_demo_timeout_sets_fallback_badge_flag(monkeypatch):
    from evidenceflow.ui.client import format_backup_mode_badge

    settings = get_settings()
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "AIzaSyFakeKeyForDemoTimeout12345")
    monkeypatch.setattr(settings, "DEMO_MODE", True)
    monkeypatch.setattr(settings, "DEMO_LLM_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(settings, "DEMO_LLM_MAX_RETRIES", 1)
    monkeypatch.setattr(settings, "DEMO_FALLBACK_POLICY", "fallback_answer")
    monkeypatch.setattr(settings, "LLM_RETRY_BACKOFF_SECONDS", 0.0)

    def hang(*_args, **_kwargs):
        time.sleep(0.25)
        return MagicMock(text="too late")

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = hang

    state = EvidenceFlowState(
        query="What is the default of synth_demo_knob in PostgreSQL 16?",
        target_version="16",
        retrieved_passages=[{
            "chunk_id": "pg16-synth-demo-knob",
            "doc_name": "runtime-config-client.html",
            "section": "Client Defaults",
            "title": "synth_demo_knob ( integer )",
            "content": "Parameter: synth_demo_knob ( integer )\n\nThe default is 99.",
        }],
    )

    with (
        patch("evidenceflow.graph.nodes.answer_writer._get_writer_client", return_value=mock_client),
        patch("evidenceflow.memory.corpus_settings.get_corpus_settings", return_value={"synth_demo_knob"}),
    ):
        res = answer_writer_node(state)

    assert res["synthesis_mode"] == "fallback"
    assert res["audit_trail"][-1]["retry_count"] == 1
    assert res["audit_trail"][-1]["gemini_attempts"] == 2
    badge = format_backup_mode_badge({"synthesis_mode": res["synthesis_mode"], "circuit_breaker_open": False})
    assert badge is not None
    assert "Backup Mode" in badge["label"]


def test_shared_request_deadline_stops_second_node_and_abstain_policy(monkeypatch):
    from evidenceflow.config import Settings
    from evidenceflow.llm_resilience import request_gemini_deadline
    from evidenceflow.ui.client import format_backup_mode_badge

    # Default policy is 'abstain' and deadline is 20s; invalid values rejected
    demo_cfg = Settings(_env_file=None, DEMO_MODE=True)
    assert demo_cfg.DEMO_REQUEST_GEMINI_DEADLINE_SECONDS == 20.0
    assert demo_cfg.DEMO_FALLBACK_POLICY == "abstain"
    with pytest.raises(ValueError, match="DEMO_FALLBACK_POLICY"):
        Settings(_env_file=None, DEMO_MODE=True, DEMO_FALLBACK_POLICY="invalid_mode")

    # Shared deadline stops later Gemini calls immediately once exhausted
    mock_client = MagicMock()

    def slow_hang(*_args, **_kwargs):
        time.sleep(0.35)
        return MagicMock(text="too late")

    mock_client.models.generate_content.side_effect = slow_hang

    cb = CircuitBreaker(failure_threshold=5, cooldown_seconds=10.0)
    with request_gemini_deadline(timeout_seconds=0.06):
        r1 = invoke_gemini_with_resilience(
            client=mock_client,
            model="gemini-3.5-flash-lite",
            contents="call 1 (contradiction)",
            breaker=cb,
            timeout_seconds=5.0,
            max_retries=2,
            backoff_seconds=2.0,
        )
        r2 = invoke_gemini_with_resilience(
            client=mock_client,
            model="gemini-3.5-flash-lite",
            contents="call 2 (answer_writer)",
            breaker=cb,
            timeout_seconds=5.0,
            max_retries=2,
            backoff_seconds=2.0,
        )
    assert r1.ok is False and r1.timed_out is True and r1.attempts == 1
    assert r2.ok is False and r2.timed_out is True and r2.attempts == 0
    assert r2.error == "REQUEST_DEADLINE_EXCEEDED"
    assert mock_client.models.generate_content.call_count == 1

    # DEMO_FALLBACK_POLICY='abstain' returns busy message + backup badge + abstained=True
    settings = get_settings()
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "AIzaSyFakeKeyForDemoAbstain12345")
    monkeypatch.setattr(settings, "DEMO_MODE", True)
    monkeypatch.setattr(settings, "DEMO_REQUEST_GEMINI_DEADLINE_SECONDS", 0.05)
    monkeypatch.setattr(settings, "DEMO_FALLBACK_POLICY", "abstain")
    monkeypatch.setattr(settings, "LLM_RETRY_BACKOFF_SECONDS", 0.0)

    state = EvidenceFlowState(
        query="What is the default of synth_busy_knob in PostgreSQL 16?",
        target_version="16",
        retrieved_passages=[{
            "chunk_id": "pg16-synth-busy-knob",
            "doc_name": "runtime-config-client.html",
            "section": "Client Defaults",
            "title": "synth_busy_knob ( integer )",
            "content": "Parameter: synth_busy_knob ( integer )\n\nThe default is 42.",
        }],
    )
    with (
        patch("evidenceflow.graph.nodes.answer_writer._get_writer_client", return_value=mock_client),
        request_gemini_deadline(timeout_seconds=0.05),
    ):
        res = answer_writer_node(state)

    assert res["is_abstained"] is True
    assert res["abstention_code"] == "GEMINI_BUSY"
    assert "Gemini is busy, please try an example question" in res["draft_answer"]
    assert res["synthesis_mode"] == "fallback"
    badge = format_backup_mode_badge({
        "synthesis_mode": res["synthesis_mode"],
        "abstention_code": res["abstention_code"],
        "circuit_breaker_open": False,
    })
    assert badge is not None
    assert "Backup Mode Active" in badge["label"]
    assert "Gemini Busy" in badge["label"]
