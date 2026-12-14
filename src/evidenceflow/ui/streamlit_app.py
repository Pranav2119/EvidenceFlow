"""Streamlit demo frontend for EvidenceFlow AI calling FastAPI /v1/query."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional

from dotenv import load_dotenv
import streamlit as st

from evidenceflow.ui import client as ui_client
from evidenceflow.ui.client import (
    DEFAULT_API_URL,
    EXAMPLE_QUESTIONS,
    ApiClientError,
    check_visitor_limits,
    format_backup_mode_badge,
    format_cost_display,
    format_friendly_error,
    format_latency_display,
    format_verification_badge,
    generate_session_thread_id,
    get_server_api_key,
    get_visitor_limits,
    is_demo_mode,
)

load_dotenv(override=False)

VERSION_OPTIONS = ["Auto-detect", "16", "15", "14"]


def _select_example(example: Dict[str, Optional[str]]) -> None:
    """Apply an example prompt and version scope cleanly prior to widget rerun."""
    st.session_state["question_input"] = example.get("query") or ""
    ver = example.get("version")
    st.session_state["version_choice"] = ver if ver in {"14", "15", "16"} else "Auto-detect"


def _render_result(result: Dict[str, Any]) -> None:
    badge = format_verification_badge(result)
    if badge["tone"] == "success":
        st.success(f"**{badge['label']}** — {badge['detail']}")
    elif badge["tone"] == "warning":
        st.warning(f"**{badge['label']}** — {badge['detail']}")
    else:
        st.error(f"**{badge['label']}** — {badge['detail']}")

    backup_badge = format_backup_mode_badge(result)
    if backup_badge is not None:
        st.info(f"**{backup_badge['label']}** — {backup_badge['detail']}")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Latency", format_latency_display(result.get("latency_ms")))
    is_cache_hit = bool(result.get("cache_hit", False))
    cost_label = format_cost_display(result.get("estimated_cost_usd"), cache_hit=is_cache_hit)
    col2.metric(
        "Estimated Cost",
        "$0.000000" if is_cache_hit else cost_label,
        delta="Cache Hit ($0)" if is_cache_hit else None,
        help=cost_label,
    )
    target_ver = result.get("target_version") or "Auto"
    if result.get("prior_version"):
        target_ver = f"{result['prior_version']} vs {target_ver}"
    col3.metric("PG Version", str(target_ver))
    cache_label = f"HIT ({result.get('cached_layer') or 'L1'})" if is_cache_hit else "MISS"
    col4.metric("Cache", cache_label)

    st.subheader("Answer")
    st.markdown(result.get("answer") or "_No answer returned._")

    citations = result.get("citations") or []
    st.subheader(f"Cited Sources ({len(citations)})")
    if not citations:
        st.caption("No verified citations returned (request abstained or guardrailed).")
    else:
        for idx, cit in enumerate(citations, start=1):
            verified_tag = "Verified" if cit.get("is_verified") else "Unverified"
            title = f"[{idx}] {cit.get('chunk_id', 'unknown')} — {cit.get('doc_name', '')} ({verified_tag})"
            with st.expander(title, expanded=(idx == 1)):
                if cit.get("section"):
                    st.caption(f"Section: {cit['section']}")
                if cit.get("quote"):
                    st.code(cit["quote"], language="text")
                if cit.get("chunk_hash"):
                    st.caption(f"SHA-256: `{cit['chunk_hash']}`")

    st.caption(
        f"Thread: `{result.get('thread_id', '')}`"
        + (f" | Turn: `{result['turn_id']}`" if result.get("turn_id") else "")
        + " | On Gemini free tier, estimated cost is a paid-rate reference estimate ($0 on cache hits)."
    )


def main() -> None:
    st.set_page_config(
        page_title="EvidenceFlow AI — PostgreSQL Versioned RAG Demo",
        page_icon=":shield:",
        layout="wide",
    )

    demo_mode = is_demo_mode()

    if "session_thread_id" not in st.session_state:
        st.session_state["session_thread_id"] = generate_session_thread_id()
    if "question_input" not in st.session_state:
        st.session_state["question_input"] = EXAMPLE_QUESTIONS[0]["query"] or ""
    if "version_choice" not in st.session_state:
        st.session_state["version_choice"] = "16"
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None
    if "last_error" not in st.session_state:
        st.session_state["last_error"] = None
    if "last_limit_notice" not in st.session_state:
        st.session_state["last_limit_notice"] = None
    if "visitor_query_timestamps" not in st.session_state:
        st.session_state["visitor_query_timestamps"] = []

    limits = get_visitor_limits()

    st.title("EvidenceFlow AI — Inspectable PostgreSQL RAG")
    st.caption(
        "Calls the FastAPI `/v1/query` endpoint with hybrid Qdrant retrieval, cross-encoder reranking, "
        "L1/L1.5 citation & value verification, and fail-closed guardrails."
    )
    st.caption(
        "Privacy note: In production (`LOG_QUERY_TEXT=false`), your question text is not written to application logs, "
        "and each browser session receives an isolated random thread ID."
    )

    api_url = (os.getenv("EVIDENCEFLOW_API_URL") or DEFAULT_API_URL).strip()
    api_key_override = ""
    enable_cache = True
    enable_memory = False
    thread_id = st.session_state["session_thread_id"]

    with st.sidebar:
        st.header("Query Options")
        st.selectbox(
            "Target PostgreSQL Version",
            options=VERSION_OPTIONS,
            key="version_choice",
        )
        if not demo_mode:
            enable_cache = st.checkbox("Enable Redis Scoped Cache", value=True)
            enable_memory = st.checkbox("Enable Neo4j Conversational Memory", value=False)
            thread_id = st.text_input("Thread ID", value=st.session_state["session_thread_id"])
            st.divider()
            st.header("API Connection")
            api_url = st.text_input("FastAPI Base URL", value=api_url)
            api_key_override = st.text_input(
                "API Key Override (optional)",
                value="",
                type="password",
                help="Server-side API_KEY / EVIDENCEFLOW_API_KEY is used automatically and never sent to the browser.",
            )
        else:
            st.info("Public Demo Mode active (server-managed API key; fixed safe cache/memory defaults).")

        if st.button("Check /health"):
            try:
                health = ui_client.fetch_health(api_url)
                if health.get("status") == "ok":
                    st.success(f"API healthy: {health.get('checks', {})}")
                else:
                    st.warning(f"API degraded: {health}")
            except ApiClientError as exc:
                st.error(format_friendly_error(exc))

    st.markdown("**Try an example question** (includes a version-mixup and an unsafe prompt-injection probe):")
    btn_cols = st.columns(3)
    for idx, ex in enumerate(EXAMPLE_QUESTIONS):
        col = btn_cols[idx % 3]
        col.button(
            ex["label"] or f"Example {idx + 1}",
            key=f"ex_{idx}",
            use_container_width=True,
            on_click=_select_example,
            args=(ex,),
        )

    with st.form("query_form", clear_on_submit=False):
        query_text = st.text_area(
            "Question",
            key="question_input",
            height=90,
            placeholder="Ask a versioned PostgreSQL 14/15/16 configuration question...",
        )
        st.caption(
            f"Visitor limits: max {limits['max_query_length']} characters, "
            f"{int(limits['cooldown_seconds'])}s cooldown between questions, "
            f"{limits['max_per_hour']} questions/hour per session."
        )
        submitted = st.form_submit_button("Run Query", type="primary")

    if submitted:
        allowed, limit_msg, pruned_ts = check_visitor_limits(
            query_text,
            st.session_state.get("visitor_query_timestamps", []),
        )
        st.session_state["visitor_query_timestamps"] = pruned_ts
        if not allowed:
            st.session_state["last_limit_notice"] = limit_msg
            st.session_state["last_error"] = None
        else:
            st.session_state["last_limit_notice"] = None
            st.session_state["visitor_query_timestamps"] = pruned_ts + [time.time()]
            selected_version: Optional[str] = (
                None if st.session_state["version_choice"] == "Auto-detect" else st.session_state["version_choice"]
            )
            effective_key = api_key_override.strip() or get_server_api_key()
            progress_box = st.empty()
            slow_note_box = st.empty()

            def _on_progress_status(message: str, is_slow_note: bool) -> None:
                if is_slow_note:
                    slow_note_box.info(message)
                else:
                    progress_box.info(message)

            with st.spinner("Querying /v1/query..."):
                try:
                    response = ui_client.run_query_with_progress(
                        lambda: ui_client.query_api(
                            api_url=api_url,
                            api_key=effective_key,
                            query=query_text,
                            version=selected_version,
                            thread_id=thread_id,
                            enable_cache=enable_cache,
                            enable_memory=enable_memory,
                        ),
                        on_status=_on_progress_status,
                    )
                    st.session_state["last_result"] = response
                    st.session_state["last_error"] = None
                except (ApiClientError, ValueError) as exc:
                    st.session_state["last_error"] = format_friendly_error(exc)
                finally:
                    progress_box.empty()
                    slow_note_box.empty()

    if st.session_state.get("last_limit_notice"):
        st.warning(st.session_state["last_limit_notice"])

    if st.session_state.get("last_error"):
        st.error(st.session_state["last_error"])

    if st.session_state.get("last_result"):
        st.divider()
        _render_result(st.session_state["last_result"])


if __name__ == "__main__":
    main()
