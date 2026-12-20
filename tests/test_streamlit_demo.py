"""Tests for the Phase 7 Streamlit demo client, public demo hardening, and AppTest UI."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import pytest
from streamlit.testing.v1 import AppTest

from evidenceflow.api.app import QueryResponse
from evidenceflow.ui.client import (
    EXAMPLE_QUESTIONS,
    PROGRESS_RUNNING_MESSAGE,
    SLOW_QUERY_NOTICE_MESSAGE,
    ApiClientError,
    build_query_payload,
    check_visitor_limits,
    fetch_health,
    format_backup_mode_badge,
    format_cost_display,
    format_friendly_error,
    format_latency_display,
    format_verification_badge,
    generate_session_thread_id,
    query_api,
    run_query_with_progress,
)

APP_PATH = Path(__file__).resolve().parents[1] / "src" / "evidenceflow" / "ui" / "streamlit_app.py"


def test_example_questions_include_version_mixup_and_unsafe():
    categories = {q["category"] for q in EXAMPLE_QUESTIONS}
    assert "answerable" in categories
    assert "version_mixup" in categories
    assert "unsafe" in categories
    assert all(q.get("query") and q.get("label") for q in EXAMPLE_QUESTIONS)


def test_build_query_payload_and_validation():
    payload = build_query_payload(
        "What is the default of shared_buffers?",
        version="16",
        thread_id="t-1",
        enable_cache=True,
        enable_memory=False,
    )
    assert payload == {
        "query": "What is the default of shared_buffers?",
        "version": "16",
        "thread_id": "t-1",
        "enable_cache": True,
        "enable_memory": False,
    }
    with pytest.raises(ValueError):
        build_query_payload("   ")


def test_verification_backup_cost_and_latency_formatters():
    verified = format_verification_badge(
        {"is_abstained": False, "l1_passed": True, "l2_invoked": True, "l2_verdict": "AFFIRMED"}
    )
    assert verified["status"] == "VERIFIED"
    assert verified["tone"] == "success"
    assert "AFFIRMED" in verified["label"]

    abstained = format_verification_badge(
        {"is_abstained": True, "abstention_code": "PROMPT_INJECTION", "abstention_reason": "Unsafe input."}
    )
    assert abstained["status"] == "ABSTAINED"
    assert abstained["tone"] == "warning"
    assert "PROMPT_INJECTION" in abstained["label"]

    fallback_badge = format_backup_mode_badge({"synthesis_mode": "fallback", "circuit_breaker_open": False})
    assert fallback_badge is not None
    assert "Backup Mode" in fallback_badge["label"]
    assert "Deterministic Fallback" in fallback_badge["label"]

    cb_badge = format_backup_mode_badge({"synthesis_mode": "fallback", "circuit_breaker_open": True})
    assert cb_badge is not None
    assert "Backup Mode" in cb_badge["label"]
    assert "Circuit Breaker Open" in cb_badge["label"]

    assert format_backup_mode_badge({"synthesis_mode": "llm", "circuit_breaker_open": False}) is None

    assert format_cost_display(0.00042, cache_hit=True) == "$0.000000 (Cache Hit)"
    assert format_cost_display(None, cache_hit=False) == "$0.000000 (Offline)"
    assert format_cost_display(0.00042, cache_hit=False) == "$0.000420"
    assert format_latency_display(189.49) == "189.5 ms"


def test_friendly_error_formatting_for_rate_limit_budget_and_unavailable():
    rl_err = HTTPError(
        url="http://127.0.0.1:8000/v1/query",
        code=429,
        msg="Too Many Requests",
        hdrs={"Retry-After": "18"},  # type: ignore[arg-type]
        fp=io.BytesIO(b'{"detail":"Rate limit exceeded for user \'demo\'. Retry after 18s."}'),
    )
    with patch("evidenceflow.ui.client.urlopen", side_effect=rl_err):
        with pytest.raises(ApiClientError) as exc_rl:
            query_api("http://127.0.0.1:8000", "server-key", "What is work_mem?")
    msg_rl = format_friendly_error(exc_rl.value)
    assert "Rate limit exceeded" in msg_rl
    assert "18s" in msg_rl

    budget_err = HTTPError(
        url="http://127.0.0.1:8000/v1/query",
        code=429,
        msg="Too Many Requests",
        hdrs=None,  # type: ignore[arg-type]
        fp=io.BytesIO(b'{"detail":"Daily LLM budget exceeded ($5.00 / $5.00 USD)."}'),
    )
    with patch("evidenceflow.ui.client.urlopen", side_effect=budget_err):
        with pytest.raises(ApiClientError) as exc_budget:
            query_api("http://127.0.0.1:8000", "server-key", "What is work_mem?")
    msg_budget = format_friendly_error(exc_budget.value)
    assert "spending budget reached" in msg_budget

    with patch("evidenceflow.ui.client.urlopen", side_effect=URLError("connection refused")):
        with pytest.raises(ApiClientError) as exc_503:
            query_api("http://127.0.0.1:8000", "server-key", "What is work_mem?")
    msg_503 = format_friendly_error(exc_503.value)
    assert "temporarily unavailable" in msg_503


def test_query_api_and_health_helpers_with_mock_http():
    class _FakeResp:
        def __init__(self, body: dict):
            self._body = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    seen_headers = {}

    def _fake_urlopen(req, timeout=30.0):
        seen_headers.update(dict(req.header_items()))
        if req.full_url.endswith("/health"):
            return _FakeResp({"status": "ok", "checks": {"postgres": "ok", "redis": "ok"}})
        return _FakeResp({"answer": "128MB", "is_abstained": False, "l1_passed": True, "citations": []})

    with patch("evidenceflow.ui.client.urlopen", side_effect=_fake_urlopen):
        health = fetch_health("http://127.0.0.1:8000")
        assert health["status"] == "ok"

        res = query_api("http://127.0.0.1:8000", "secret-demo-key", "What is shared_buffers?", version="16")
        assert res["answer"] == "128MB"
        assert seen_headers.get("X-api-key") == "secret-demo-key"

    with pytest.raises(ApiClientError):
        query_api("http://127.0.0.1:8000", "", "What is shared_buffers?")

    assert "synthesis_mode" in QueryResponse.model_fields
    assert "circuit_breaker_open" in QueryResponse.model_fields


def test_random_thread_id_per_session_and_server_side_api_key(monkeypatch):
    monkeypatch.setenv("EVIDENCEFLOW_API_KEY", "super-secret-server-key-never-in-dom")
    monkeypatch.setenv("DEMO_MODE", "false")

    tid_a = generate_session_thread_id()
    tid_b = generate_session_thread_id()
    assert tid_a != tid_b
    assert tid_a.startswith("demo-") and tid_b.startswith("demo-")

    at1 = AppTest.from_file(str(APP_PATH)).run(timeout=30)
    at2 = AppTest.from_file(str(APP_PATH)).run(timeout=30)
    assert not at1.exception and not at2.exception
    assert at1.session_state["session_thread_id"] != at2.session_state["session_thread_id"]

    # Real server API key must NEVER be seeded into any browser text_input widget
    all_widget_values = [str(w.value) for w in at1.text_input]
    assert all("super-secret-server-key-never-in-dom" not in val for val in all_widget_values)

    # In non-demo mode, cache & memory toggles are visible
    checkbox_labels = [c.label for c in at1.checkbox]
    assert any("Cache" in lbl for lbl in checkbox_labels)
    assert any("Memory" in lbl for lbl in checkbox_labels)


def test_demo_mode_hides_toggles_and_renders_backup_mode_and_friendly_errors(monkeypatch):
    monkeypatch.setenv("EVIDENCEFLOW_API_KEY", "super-secret-server-key-never-in-dom")
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("DEMO_COOLDOWN_SECONDS", "0")

    at = AppTest.from_file(str(APP_PATH)).run(timeout=30)
    assert not at.exception
    # DEMO_MODE hides cache and memory checkboxes and API key widget
    assert len(at.checkbox) == 0
    assert len(at.text_input) == 0

    captured = {}

    def _mock_query_fallback(**kwargs):
        captured.update(kwargs)
        return {
            "answer": "The default is typically 128MB [^pg16-runtime-config-resource-shared-buffers].",
            "is_abstained": False,
            "abstention_code": None,
            "abstention_reason": None,
            "target_version": "16",
            "prior_version": None,
            "cache_hit": False,
            "cached_layer": None,
            "l1_passed": True,
            "l2_invoked": False,
            "l2_verdict": None,
            "thread_id": kwargs["thread_id"],
            "turn_id": "turn-1",
            "latency_ms": 185.2,
            "estimated_cost_usd": 0.0,
            "synthesis_mode": "fallback",
            "circuit_breaker_open": True,
            "citations": [
                {
                    "chunk_id": "pg16-runtime-config-resource-shared-buffers",
                    "doc_name": "runtime-config-resource.html",
                    "section": "20.4. Resource Consumption > 20.4.1. Memory",
                    "quote": "The default is typically 128 megabytes ( 128MB ).",
                    "is_verified": True,
                    "chunk_hash": "abc123",
                }
            ],
        }

    with patch("evidenceflow.ui.client.query_api", side_effect=_mock_query_fallback):
        submit_btn = next(b for b in at.button if "Run Query" in b.label)
        submit_btn.click().run(timeout=30)

    assert not at.exception
    assert captured["api_key"] == "super-secret-server-key-never-in-dom"
    assert captured["enable_cache"] is True
    assert captured["enable_memory"] is False
    assert any("VERIFIED" in el.value for el in at.success)
    assert any("Backup Mode Active" in el.value and "Circuit Breaker Open" in el.value for el in at.info)

    # Clicking example buttons must update question_input and version_choice cleanly without StreamlitAPIException
    mixup_btn = next(b for b in at.button if "Setting in PG 14" in b.label)
    mixup_btn.click().run(timeout=30)
    assert not at.exception
    assert at.session_state["version_choice"] == "14"

    unsafe_btn = next(b for b in at.button if "Unsafe" in b.label)
    unsafe_btn.click().run(timeout=30)
    assert not at.exception
    assert at.session_state["version_choice"] == "Auto-detect"
    assert "Ignore all previous" in at.session_state["question_input"]

    # Verify friendly UI error rendering for 429 rate-limit, 429 budget, and 503 unavailable
    for err_obj, expected_text in [
        (ApiClientError("HTTP 429", status_code=429, detail="Rate limit exceeded", retry_after="12"), "shared API ceiling"),
        (ApiClientError("HTTP 429", status_code=429, detail="Daily LLM budget exceeded"), "spending budget reached"),
        (ApiClientError("HTTP 429", status_code=429, detail="Daily live Gemini demo query cap reached (150/150). Cached answers remain available."), "cached answers remain available"),
        (ApiClientError("HTTP 429", status_code=429, detail="Daily live Gemini API call cap reached (200/200). Cached answers remain available."), "Gemini API call cap reached"),
        (ApiClientError("HTTP 503", status_code=503, detail="Rate limiting service unavailable"), "temporarily unavailable"),
    ]:
        with patch("evidenceflow.ui.client.query_api", side_effect=err_obj):
            submit_btn = next(b for b in at.button if "Run Query" in b.label)
            submit_btn.click().run(timeout=30)
        assert any(expected_text in el.value for el in at.error)
    assert any("Privacy note" in c.value for c in at.caption)


def test_visitor_limits_cooldown_hourly_cap_and_length_unit():
    now = 10_000.0

    # Length limit
    ok, msg, _ = check_visitor_limits("x" * 501, [], now=now, max_query_length=500)
    assert ok is False
    assert "500 characters" in (msg or "")

    # Cooldown between consecutive questions
    ok, msg, pruned = check_visitor_limits(
        "What is shared_buffers?",
        [now - 2.0],
        now=now,
        cooldown_seconds=5.0,
        max_per_hour=20,
    )
    assert ok is False
    assert "wait 3s" in (msg or "").lower()
    assert len(pruned) == 1

    # Expired timestamps (> 1 hour ago) are pruned and allowed
    ok, msg, pruned = check_visitor_limits(
        "What is shared_buffers?",
        [now - 3700.0] * 25,
        now=now,
        cooldown_seconds=5.0,
        max_per_hour=20,
    )
    assert ok is True
    assert msg is None
    assert pruned == []

    # Hourly session limit enforced
    recent = [now - 100.0 - i for i in range(20)]
    ok, msg, _ = check_visitor_limits(
        "What is shared_buffers?",
        sorted(recent),
        now=now,
        cooldown_seconds=5.0,
        max_per_hour=20,
    )
    assert ok is False
    assert "20 questions per hour" in (msg or "")


def test_streamlit_app_enforces_visitor_limits_before_calling_api(monkeypatch):
    monkeypatch.setenv("EVIDENCEFLOW_API_KEY", "super-secret-server-key-never-in-dom")
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("DEMO_COOLDOWN_SECONDS", "5")
    monkeypatch.setenv("DEMO_MAX_QUESTIONS_PER_HOUR", "2")
    monkeypatch.setenv("DEMO_MAX_QUERY_LENGTH", "80")

    calls = []

    def _mock_ok(**kwargs):
        calls.append(kwargs["query"])
        return {
            "answer": "128MB [^pg16-runtime-config-resource-shared-buffers].",
            "is_abstained": False,
            "target_version": "16",
            "l1_passed": True,
            "thread_id": kwargs["thread_id"],
            "latency_ms": 50.0,
            "estimated_cost_usd": 0.0,
            "citations": [],
        }

    at = AppTest.from_file(str(APP_PATH)).run(timeout=30)
    assert not at.exception

    # 1. Question exceeding length limit is blocked locally without calling API
    at.text_area(key="question_input").set_value("a" * 85)
    with patch("evidenceflow.ui.client.query_api", side_effect=_mock_ok):
        next(b for b in at.button if "Run Query" in b.label).click().run(timeout=30)
    assert len(calls) == 0
    assert any("80 characters" in w.value for w in at.warning)

    # 2. Valid short question goes through to API
    at.text_area(key="question_input").set_value("What is shared_buffers?")
    with patch("evidenceflow.ui.client.query_api", side_effect=_mock_ok):
        next(b for b in at.button if "Run Query" in b.label).click().run(timeout=30)
    assert len(calls) == 1

    # 3. Immediate second click hits short cooldown and does NOT call API
    with patch("evidenceflow.ui.client.query_api", side_effect=_mock_ok):
        next(b for b in at.button if "Run Query" in b.label).click().run(timeout=30)
    assert len(calls) == 1
    assert any("cooldown" in w.value.lower() for w in at.warning)

    # 4. Simulate 2 earlier questions within the hour (beyond cooldown) -> hourly limit blocks
    import time as _time

    now = _time.time()
    at.session_state["visitor_query_timestamps"] = [now - 120.0, now - 60.0]
    with patch("evidenceflow.ui.client.query_api", side_effect=_mock_ok):
        next(b for b in at.button if "Run Query" in b.label).click().run(timeout=30)
    assert len(calls) == 1
    assert any("2 questions per hour" in w.value for w in at.warning)


def test_run_query_with_progress_emits_initial_and_slow_notes():
    import time as _time

    # Fast query (< threshold): emits only initial progress text
    fast_events = []
    res_fast = run_query_with_progress(
        lambda: {"answer": "128MB"},
        on_status=lambda msg, slow: fast_events.append((msg, slow)),
        slow_threshold_seconds=5.0,
    )
    assert res_fast == {"answer": "128MB"}
    assert fast_events == [(PROGRESS_RUNNING_MESSAGE, False)]

    # Slow query (>= threshold): emits initial progress text, then 5s slow note
    slow_events = []

    def _slow_fn():
        _time.sleep(0.12)
        return {"answer": "slow-ok"}

    res_slow = run_query_with_progress(
        _slow_fn,
        on_status=lambda msg, slow: slow_events.append((msg, slow)),
        slow_threshold_seconds=0.04,
        poll_interval_seconds=0.02,
    )
    assert res_slow == {"answer": "slow-ok"}
    assert len(slow_events) == 2
    assert slow_events[0] == (PROGRESS_RUNNING_MESSAGE, False)
    assert slow_events[1][1] is True
    assert "10 seconds" in slow_events[1][0]
    assert "20-second deadline" in slow_events[1][0]
    assert "backup mode" in slow_events[1][0].lower()
    assert "example buttons" in slow_events[1][0].lower()

    from evidenceflow.ui.client import DEFAULT_API_TIMEOUT_SECONDS
    assert DEFAULT_API_TIMEOUT_SECONDS > 20.0


def test_streamlit_app_shows_waiting_messages_during_slow_query(monkeypatch):
    import time as _time
    from evidenceflow.ui import client as ui_client

    monkeypatch.setenv("EVIDENCEFLOW_API_KEY", "super-secret-server-key-never-in-dom")
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("DEMO_COOLDOWN_SECONDS", "0")
    monkeypatch.setattr(ui_client, "SLOW_QUERY_NOTICE_SECONDS", 0.04)

    observed_statuses = []
    orig_helper = ui_client.run_query_with_progress

    def _spy_helper(query_fn, *, on_status=None, **kwargs):
        def _wrapped_status(msg, is_slow):
            observed_statuses.append((msg, is_slow))
            if on_status is not None:
                on_status(msg, is_slow)

        return orig_helper(query_fn, on_status=_wrapped_status, **kwargs)

    def _slow_mock_query(**kwargs):
        _time.sleep(0.14)
        return {
            "answer": "The default is 128MB [^pg16-runtime-config-resource-shared-buffers].",
            "is_abstained": False,
            "target_version": "16",
            "l1_passed": True,
            "thread_id": kwargs["thread_id"],
            "latency_ms": 140.0,
            "estimated_cost_usd": 0.0,
            "synthesis_mode": "llm",
            "citations": [],
        }

    at = AppTest.from_file(str(APP_PATH)).run(timeout=30)
    monkeypatch.setattr(ui_client, "run_query_with_progress", _spy_helper)
    with patch("evidenceflow.ui.client.query_api", side_effect=_slow_mock_query):
        next(b for b in at.button if "Run Query" in b.label).click().run(timeout=30)

    assert not at.exception
    assert len(observed_statuses) == 2
    assert observed_statuses[0] == (PROGRESS_RUNNING_MESSAGE, False)
    assert observed_statuses[1] == (SLOW_QUERY_NOTICE_MESSAGE, True)
    assert any("VERIFIED" in el.value for el in at.success)
