"""
Standalone Replay Demo for EvidenceFlow AI.

Reads pre-recorded real API responses from docs/demo_replay.json with:
  - NO backend server required
  - NO API key required
  - NO heavy ML/database dependencies (only streamlit; see requirements-replay.txt)

Run locally:
    streamlit run src/evidenceflow/ui/replay_app.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

REPO_URL = "https://github.com/Pranav2119/EvidenceFlow"
DEFAULT_REPLAY_PATH = Path(__file__).resolve().parents[3] / "docs" / "demo_replay.json"


def load_replay_data(path: Optional[Path] = None) -> Dict[str, Any]:
    """Loads recorded replay responses from docs/demo_replay.json."""
    env_path = os.getenv("EVIDENCEFLOW_REPLAY_PATH", "").strip()
    target = path or (Path(env_path) if env_path else DEFAULT_REPLAY_PATH)
    if not target.exists():
        raise FileNotFoundError(
            f"Replay dataset not found at {target}. "
            "Run scripts/record_replay.py against a running EvidenceFlow API to generate it."
        )
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise ValueError("Invalid replay JSON: expected an object with an 'entries' list.")
    return data


def format_replay_banner(data: Dict[str, Any]) -> str:
    """Returns the required non-live disclosure banner text."""
    recorded_date = str(data.get("recorded_date") or data.get("recorded_at") or "unknown date")
    return f"Recorded real responses from the running system on {recorded_date}. Not live."


def format_verification_badge(response: Dict[str, Any]) -> Dict[str, str]:
    """Maps a recorded QueryResponse dictionary into a display-ready Verified / Abstained badge."""
    if response.get("is_abstained"):
        code = response.get("abstention_code") or "ABSTAINED"
        reason = response.get("abstention_reason") or "Request refused by grounding or safety guardrails."
        return {
            "status": "ABSTAINED",
            "label": f"ABSTAINED — {code}",
            "tone": "warning",
            "detail": str(reason),
        }
    if response.get("l1_passed"):
        verdict = response.get("l2_verdict")
        suffix = f" + L2 {verdict}" if response.get("l2_invoked") and verdict else ""
        return {
            "status": "VERIFIED",
            "label": f"VERIFIED (L1 Citation & Value Checks Passed{suffix})",
            "tone": "success",
            "detail": "All claims match retrieved official PostgreSQL documentation.",
        }
    return {
        "status": "UNVERIFIED",
        "label": "UNVERIFIED",
        "tone": "error",
        "detail": "Verification status unavailable.",
    }


def format_backup_mode_badge(response: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """Returns a Backup Mode notice when deterministic fallback or circuit breaker was used."""
    cb_open = bool(response.get("circuit_breaker_open", False))
    synth = str(response.get("synthesis_mode") or "").strip().lower()
    if cb_open:
        return {
            "label": "Backup Mode Active — Gemini Circuit Breaker Open",
            "detail": "Live Gemini calls were paused after repeated failures; deterministic fallback was used.",
        }
    if synth == "fallback":
        if str(response.get("abstention_code") or "").strip().upper() == "GEMINI_BUSY":
            return {
                "label": "Backup Mode Active — Gemini Busy",
                "detail": "Gemini is busy, please try an example question.",
            }
        return {
            "label": "Backup Mode Active — Deterministic Fallback Synthesizer",
            "detail": "Response was synthesized without live Gemini generation; verification rules remained enforced.",
        }
    return None


def format_cost_display(estimated_cost_usd: Optional[float], *, cache_hit: bool = False) -> str:
    if cache_hit:
        return "$0.000000 (Cache Hit)"
    if estimated_cost_usd is None:
        return "$0.000000 (Offline)"
    return f"${float(estimated_cost_usd):.6f}"


def format_latency_display(latency_ms: Optional[float]) -> str:
    if latency_ms is None:
        return "N/A"
    return f"{float(latency_ms):.1f} ms"


def _select_entry(idx: int) -> None:
    st.session_state["replay_selected_idx"] = idx


def _render_entry(entry: Dict[str, Any]) -> None:
    resp = entry.get("response") or {}
    st.subheader(entry.get("label") or "Recorded Query")
    st.markdown(f"**Question:** {entry.get('query', '')}")
    meta_parts = [f"Category: `{entry.get('category', 'general')}`"]
    if entry.get("requested_version"):
        meta_parts.append(f"Requested version: `PG {entry['requested_version']}`")
    if entry.get("notes"):
        meta_parts.append(str(entry["notes"]))
    st.caption(" | ".join(meta_parts))

    badge = format_verification_badge(resp)
    if badge["tone"] == "success":
        st.success(f"**{badge['label']}** — {badge['detail']}")
    elif badge["tone"] == "warning":
        st.warning(f"**{badge['label']}** — {badge['detail']}")
    else:
        st.error(f"**{badge['label']}** — {badge['detail']}")

    backup_badge = format_backup_mode_badge(resp)
    if backup_badge is not None:
        st.info(f"**{backup_badge['label']}** — {backup_badge['detail']}")

    is_cache_hit = bool(resp.get("cache_hit", False))
    cost_label = format_cost_display(resp.get("estimated_cost_usd"), cache_hit=is_cache_hit)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Latency", format_latency_display(resp.get("latency_ms")))
    col2.metric(
        "Estimated Cost",
        "$0.000000" if is_cache_hit else cost_label,
        delta="Cache Hit ($0)" if is_cache_hit else None,
        help=cost_label,
    )
    target_ver = resp.get("target_version") or entry.get("requested_version") or "Auto"
    if resp.get("prior_version"):
        target_ver = f"{resp['prior_version']} vs {target_ver}"
    col3.metric("PG Version", str(target_ver))
    cache_label = f"HIT ({resp.get('cached_layer') or 'L1'})" if is_cache_hit else "MISS"
    col4.metric("Cache", cache_label)

    st.subheader("Answer")
    st.markdown(resp.get("answer") or "_No answer recorded._")

    citations = resp.get("citations") or []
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


def main() -> None:
    st.set_page_config(
        page_title="EvidenceFlow AI — Recorded Replay Demo",
        page_icon=":shield:",
        layout="wide",
    )

    try:
        data = load_replay_data()
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        st.error(str(exc))
        return

    entries: List[Dict[str, Any]] = data.get("entries") or []
    repo_url = str(data.get("repo_url") or REPO_URL)
    model_name = str(data.get("model") or "unknown")

    st.title("EvidenceFlow AI — Inspectable PostgreSQL RAG (Replay)")
    st.info(f"**{format_replay_banner(data)}**  \nModel recorded: `{model_name}` | Zero backend or API key required.")

    st.markdown(
        f"**GitHub Repo:** [{repo_url}]({repo_url}) &nbsp;|&nbsp; "
        f"**Run it live yourself** in a few commands (see README):"
    )
    st.code(
        "# Windows PowerShell\n"
        ".\\scripts\\run_demo_local.ps1\n\n"
        "# macOS / Linux\n"
        "./scripts/run_demo_local.sh",
        language="bash",
    )

    if not entries:
        st.warning("No recorded entries found in docs/demo_replay.json.")
        return

    if "replay_selected_idx" not in st.session_state:
        st.session_state["replay_selected_idx"] = 0
    selected_idx = int(st.session_state["replay_selected_idx"])
    if selected_idx < 0 or selected_idx >= len(entries):
        selected_idx = 0

    with st.sidebar:
        st.header("About This Replay")
        st.write(
            "Every response shown here was captured directly from a real running "
            "EvidenceFlow FastAPI server (`/v1/query`). No live LLM calls are made."
        )
        st.caption(f"Recorded date: `{data.get('recorded_date') or data.get('recorded_at') or 'unknown'}`")
        st.caption(f"Model: `{model_name}`")
        st.caption(f"Entries: `{len(entries)}`")
        st.markdown(f"[View Source on GitHub]({repo_url})")

    st.markdown("**Choose a recorded question:**")
    cols = st.columns(2)
    for idx, item in enumerate(entries):
        label = item.get("label") or f"Query {idx + 1}"
        resp = item.get("response") or {}
        tag = "HIT" if resp.get("cache_hit") else ("ABSTAIN" if resp.get("is_abstained") else "VERIFIED")
        btn_type = "primary" if idx == selected_idx else "secondary"
        cols[idx % 2].button(
            f"{idx + 1}. {label} [{tag}]",
            key=f"replay_btn_{idx}",
            type=btn_type,
            use_container_width=True,
            on_click=_select_entry,
            args=(idx,),
        )

    st.divider()
    _render_entry(entries[selected_idx])


if __name__ == "__main__":
    main()
