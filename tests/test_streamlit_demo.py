"""Tests for the Phase 7 Streamlit demo client, formatting helpers, and app rendering."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import pytest
from streamlit.testing.v1 import AppTest

from evidenceflow.ui.client import (
    EXAMPLE_QUESTIONS,
    ApiClientError,
    build_query_payload,
    fetch_health,
    format_cost_display,
    format_latency_display,
    format_verification_badge,
    query_api,
)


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


def test_verification_badge_cost_and_latency_formatters():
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

    assert format_cost_display(0.00042, cache_hit=True) == "$0.000000 (Cache Hit)"
    assert format_cost_display(None, cache_hit=False) == "$0.000000 (Offline)"
    assert format_cost_display(0.00042, cache_hit=False) == "$0.000420"
    assert format_latency_display(189.49) == "189.5 ms"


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

    err = HTTPError(
        url="http://127.0.0.1:8000/v1/query",
        code=401,
        msg="Unauthorized",
        hdrs=None,  # type: ignore[arg-type]
        fp=io.BytesIO(b'{"detail":"Invalid API key"}'),
    )
    with patch("evidenceflow.ui.client.urlopen", side_effect=err):
        with pytest.raises(ApiClientError, match="401.*Invalid API key"):
            query_api("http://127.0.0.1:8000", "bad-key", "What is shared_buffers?")


def test_streamlit_app_renders_question_box_examples_and_results(monkeypatch):
    monkeypatch.setenv("EVIDENCEFLOW_API_KEY", "ci-demo-test-key")
    app_path = Path(__file__).resolve().parents[1] / "src" / "evidenceflow" / "ui" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=30)
    assert not at.exception
    assert len(at.text_area) >= 1
    assert len(at.button) >= len(EXAMPLE_QUESTIONS)

    # Simulate clicking Run Query against a mocked verified /v1/query response
    mock_verified = {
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
        "thread_id": "streamlit-demo",
        "turn_id": "turn-1",
        "latency_ms": 185.2,
        "estimated_cost_usd": 0.00051,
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
    with patch("evidenceflow.ui.client.query_api", return_value=mock_verified):
        submit_btn = next(b for b in at.button if "Run Query" in b.label)
        submit_btn.click().run(timeout=30)
    assert not at.exception
    assert any("VERIFIED" in el.value for el in at.success)
    assert any(m.label == "Latency" and "185.2 ms" in m.value for m in at.metric)
    assert any(m.label == "Estimated Cost" and "$0.000510" in m.value for m in at.metric)
    assert any("pg16-runtime-config-resource-shared-buffers" in exp.label for exp in at.expander)

    # Simulate an unsafe prompt-injection abstention badge
    mock_abstained = {
        "answer": "Request refused.",
        "is_abstained": True,
        "abstention_code": "PROMPT_INJECTION",
        "abstention_reason": "Prompt injection detected.",
        "target_version": None,
        "prior_version": None,
        "cache_hit": False,
        "cached_layer": None,
        "l1_passed": False,
        "l2_invoked": False,
        "l2_verdict": None,
        "thread_id": "streamlit-demo",
        "turn_id": "turn-2",
        "latency_ms": 22.4,
        "estimated_cost_usd": None,
        "citations": [],
    }
    with patch("evidenceflow.ui.client.query_api", return_value=mock_abstained):
        submit_btn = next(b for b in at.button if "Run Query" in b.label)
        submit_btn.click().run(timeout=30)
    assert not at.exception
    assert any("ABSTAINED" in el.value and "PROMPT_INJECTION" in el.value for el in at.warning)
