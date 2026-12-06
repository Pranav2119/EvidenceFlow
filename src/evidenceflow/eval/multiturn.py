"""
multiturn.py: Session-level multi-turn evaluation and A-E ablation runner.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Set
from pydantic import BaseModel, Field

from evidenceflow.graph.context import ConversationContext, resolve_conversation_context

logger = logging.getLogger(__name__)


class TurnExpectation(BaseModel):
    query: str
    expected_entities: List[str] = Field(default_factory=list)
    expected_versions: List[str] = Field(default_factory=list)
    expect_clarification: bool = False
    expect_reset: bool = False
    expected_decision: Literal["answer", "abstain"] = "answer"
    expected_value: Optional[str] = None


class SessionFixture(BaseModel):
    session_id: str
    turns: List[TurnExpectation]


ABLATION_MATRIX: List[Dict[str, Any]] = [
    {"id": "A", "name": "Stateless", "context": False, "checkpoint": False, "neo4j": False, "cache": False},
    {"id": "B", "name": "In-Process Context", "context": True, "checkpoint": False, "neo4j": False, "cache": False},
    {"id": "C", "name": "Checkpointed Context", "context": True, "checkpoint": True, "neo4j": False, "cache": False},
    {"id": "D", "name": "Context + Neo4j Graph", "context": True, "checkpoint": True, "neo4j": True, "cache": False},
    {"id": "E", "name": "Full + Validated Cache", "context": True, "checkpoint": True, "neo4j": True, "cache": True},
]


def load_known_settings_vocab(chunks_path: str = "data/processed/chunks.jsonl") -> Set[str]:
    """Extracts indexed snake_case PostgreSQL configuration names from chunks.jsonl."""
    path = Path(chunks_path)
    if not path.exists():
        return set()
    vocab: Set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if "Parameter:" in rec.get("content", ""):
            title = str(rec.get("title", "")).strip()
            if title:
                pname = title.split()[0].lower()
                if "_" in pname:
                    vocab.add(pname)
    return vocab


def evaluate_multiturn_sessions(
    sessions: Sequence[SessionFixture],
    known_settings: Set[str],
    resolver: Callable[[ConversationContext, str, Optional[Set[str]]], ConversationContext] = resolve_conversation_context,
) -> Dict[str, Any]:
    """Evaluates turn-level and full-session context resolution accuracy without cross-thread leakage."""
    total_turns = 0
    matched_turns = 0
    full_sessions_passed = 0
    cross_thread_leaks = 0

    for session in sessions:
        ctx = ConversationContext(thread_id=session.session_id)
        session_ok = True
        for turn in session.turns:
            total_turns += 1
            ctx = resolver(ctx, turn.query, known_settings)
            if ctx.thread_id != session.session_id:
                cross_thread_leaks += 1
                session_ok = False

            entities_ok = all(e in ctx.active_entities for e in turn.expected_entities)
            if turn.expect_reset:
                entities_ok = ctx.active_entities == [] and ctx.active_versions == []
            versions_ok = (ctx.active_versions == turn.expected_versions) if turn.expected_versions else True
            clar_ok = ctx.needs_clarification == turn.expect_clarification

            if entities_ok and versions_ok and clar_ok:
                matched_turns += 1
            else:
                session_ok = False

        if session_ok:
            full_sessions_passed += 1

    return {
        "total_sessions": len(sessions),
        "full_sessions_passed": full_sessions_passed,
        "full_session_accuracy": (full_sessions_passed / len(sessions)) if sessions else 0.0,
        "total_turns": total_turns,
        "turn_resolution_accuracy": (matched_turns / total_turns) if total_turns else 0.0,
        "cross_thread_leaks": cross_thread_leaks,
    }


def _clear_ablation_neo4j_threads(
    cond_id: str,
    repeats: int,
    sessions: Sequence[SessionFixture],
) -> None:
    """Best-effort cleanup of prior Neo4j memory nodes for isolated ablation re-runs."""
    try:
        from evidenceflow.memory.init_neo4j import drop_graph
    except Exception:
        return

    for rep in range(1, repeats + 1):
        for session in sessions:
            thread_id = f"ablation-{cond_id}-r{rep}-{session.session_id}"
            try:
                drop_graph(thread_id=thread_id)
            except Exception as exc:
                logger.debug("Skipping Neo4j cleanup for %s: %s", thread_id, exc)


def _load_clean_checkpoint(
    cp_path: Path,
    *,
    dataset_sha256: str,
    gemini_mode: str,
    repeats: int,
    expected_sessions: int,
    gemini_enabled: bool,
) -> Optional[Dict[str, Any]]:
    """Loads a saved per-condition ablation checkpoint if compatible and fallback-clean."""
    if not cp_path.exists():
        return None
    try:
        payload = json.loads(cp_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if (
        payload.get("dataset_sha256") != dataset_sha256
        or payload.get("gemini_mode") != gemini_mode
        or not payload.get("condition")
    ):
        return None
    cond_report = payload["condition"]
    if (
        cond_report.get("repeats") != repeats
        or cond_report.get("total_sessions") != expected_sessions
    ):
        return None
    if gemini_enabled and (cond_report.get("fallback_turns") or 0) > 0:
        return None
    return cond_report


def run_ae_ablation_suite(
    sessions_path: str = "data/benchmarks/multiturn_sessions_30.json",
    conditions: Optional[Sequence[str]] = None,
    gemini_enabled: bool = False,
    delay_seconds: float = 0.0,
    repeats: int = 1,
    limit_sessions: Optional[int] = None,
    checkpoint_dir: Optional[str] = None,
    resume: bool = False,
    fail_on_fallback: bool = False,
    clean_neo4j: bool = True,
) -> Dict[str, Any]:
    """Executes Conditions A-E end-to-end across a multi-turn session benchmark."""
    from evidenceflow.cache.manager import ScopedCacheManager
    from evidenceflow.config import get_settings
    from evidenceflow.eval.metrics import check_value_accuracy, get_dataset_metadata
    from evidenceflow.graph.nodes.cache_gatekeeper import set_cache_manager
    from evidenceflow.graph.workflow import run_pipeline
    from evidenceflow.observability.metrics import compute_quantiles

    raw = json.loads(Path(sessions_path).read_text(encoding="utf-8"))
    meta = get_dataset_metadata(raw)
    sessions = [SessionFixture(**s) for s in raw["sessions"]]
    if limit_sessions is not None:
        sessions = sessions[:limit_sessions]

    known_settings = load_known_settings_vocab()
    selected_ids = {c.upper() for c in conditions} if conditions else {c["id"] for c in ABLATION_MATRIX}
    matrix = [c for c in ABLATION_MATRIX if c["id"] in selected_ids]

    settings = get_settings()
    orig_key = settings.GEMINI_API_KEY
    gemini_mode = "ON" if gemini_enabled else "OFF"
    cp_root = Path(checkpoint_dir) if checkpoint_dir else None
    if cp_root is not None:
        cp_root.mkdir(parents=True, exist_ok=True)
    reports_by_id: Dict[str, Dict[str, Any]] = {}

    try:
        if not gemini_enabled:
            settings.GEMINI_API_KEY = ""

        for cond in matrix:
            if cp_root is not None and resume:
                cached_report = _load_clean_checkpoint(
                    cp_root / f"cond_{cond['id']}.json",
                    dataset_sha256=meta["dataset_sha256"],
                    gemini_mode=gemini_mode,
                    repeats=repeats,
                    expected_sessions=len(sessions) * repeats,
                    gemini_enabled=gemini_enabled,
                )
                if cached_report is not None:
                    logger.info("Resuming Condition %s from checkpoint.", cond["id"])
                    reports_by_id[cond["id"]] = cached_report
                    continue

            if clean_neo4j and cond["neo4j"]:
                _clear_ablation_neo4j_threads(cond["id"], repeats, sessions)

            set_cache_manager(ScopedCacheManager() if cond["cache"] else None)
            latencies: List[float] = []
            turn_total = 0
            turn_decision_ok = 0
            turn_full_ok = 0
            session_total = 0
            session_ok_count = 0
            cache_hits = 0
            cross_thread_leaks = 0
            total_prompt_tokens = 0
            total_completion_tokens = 0
            llm_calls_total = 0
            fallback_turns = 0

            for rep in range(1, repeats + 1):
                for session in sessions:
                    session_total += 1
                    thread_id = f"ablation-{cond['id']}-r{rep}-{session.session_id}"
                    ctx = ConversationContext(thread_id=thread_id)
                    session_passed = True

                    for turn_num, turn in enumerate(session.turns, start=1):
                        turn_total += 1
                        t0 = time.perf_counter()
                        if cond["context"]:
                            ctx = resolve_conversation_context(ctx, turn.query, known_settings)
                            if ctx.thread_id != thread_id:
                                cross_thread_leaks += 1
                                session_passed = False

                            if turn.expect_reset:
                                ok_reset = ctx.active_entities == [] and ctx.active_versions == []
                                latencies.append((time.perf_counter() - t0) * 1000.0)
                                if ok_reset:
                                    turn_decision_ok += 1
                                    turn_full_ok += 1
                                else:
                                    session_passed = False
                                continue

                            if ctx.needs_clarification:
                                latencies.append((time.perf_counter() - t0) * 1000.0)
                                dec_ok = turn.expected_decision == "abstain"
                                if dec_ok:
                                    turn_decision_ok += 1
                                    turn_full_ok += 1
                                else:
                                    session_passed = False
                                continue

                            effective_query = ctx.resolved_query or turn.query
                            effective_ver = ctx.active_versions[0] if len(ctx.active_versions) == 1 else None
                        else:
                            if turn.expect_reset:
                                latencies.append((time.perf_counter() - t0) * 1000.0)
                                session_passed = False
                                continue
                            effective_query = turn.query
                            effective_ver = turn.expected_versions[0] if (len(turn.expected_versions) == 1 and f"{turn.expected_versions[0]}" in turn.query) else None

                        state = run_pipeline(
                            query=effective_query,
                            version=effective_ver,
                            thread_id=thread_id,
                            turn_number=turn_num,
                            use_postgres_checkpointer=cond["checkpoint"],
                            enable_memory=cond["neo4j"],
                            enable_cache=cond["cache"],
                        )
                        latencies.append((time.perf_counter() - t0) * 1000.0)

                        if state.thread_id != thread_id:
                            cross_thread_leaks += 1
                            session_passed = False

                        turn_llm = 0
                        if getattr(state, "cache_hit", False):
                            cache_hits += 1
                        else:
                            audit = getattr(state, "audit_trail", [])
                            for step in audit:
                                total_prompt_tokens += step.get("prompt_tokens", 0) or 0
                                total_completion_tokens += step.get("candidate_tokens", 0) or 0
                            turn_llm = (1 if any(s.get("synthesis_mode") == "llm" for s in audit) else 0) + (
                                1 if getattr(state, "l2_invoked", False) else 0
                            )
                            llm_calls_total += turn_llm
                            if any(s.get("synthesis_mode") == "fallback" for s in audit):
                                fallback_turns += 1
                                if gemini_enabled and fail_on_fallback:
                                    raise RuntimeError(
                                        f"Gemini fallback detected during condition {cond['id']} "
                                        f"({thread_id}, turn {turn_num}); aborting to keep Gemini-ON metrics clean."
                                    )

                        observed_dec = "abstain" if state.is_abstained else "answer"
                        dec_ok = observed_dec == turn.expected_decision
                        val_ok = True
                        if turn.expected_decision == "answer" and turn.expected_value is not None:
                            val_ok = (not state.is_abstained) and check_value_accuracy(
                                state.draft_answer, turn.expected_value
                            )

                        if dec_ok:
                            turn_decision_ok += 1
                        if dec_ok and val_ok:
                            turn_full_ok += 1
                        else:
                            session_passed = False

                        if gemini_enabled and delay_seconds > 0 and turn_llm > 0:
                            time.sleep(delay_seconds * turn_llm)

                    if session_passed:
                        session_ok_count += 1

            q = compute_quantiles(latencies, (50.0, 95.0))
            cond_report = {
                "condition_id": cond["id"],
                "name": cond["name"],
                "flags": {k: cond[k] for k in ("context", "checkpoint", "neo4j", "cache")},
                "repeats": repeats,
                "total_sessions": session_total,
                "full_sessions_passed": session_ok_count,
                "full_session_accuracy": round(session_ok_count / session_total, 4) if session_total else 0.0,
                "total_turns": turn_total,
                "turn_decision_accuracy": round(turn_decision_ok / turn_total, 4) if turn_total else 0.0,
                "turn_full_accuracy": round(turn_full_ok / turn_total, 4) if turn_total else 0.0,
                "cross_thread_leaks": cross_thread_leaks,
                "cache_hits": cache_hits,
                "cache_hit_rate": round(cache_hits / turn_total, 4) if turn_total else 0.0,
                "latency_p50_ms": round(q[50.0], 2),
                "latency_p95_ms": round(q[95.0], 2),
                "total_prompt_tokens": total_prompt_tokens,
                "total_completion_tokens": total_completion_tokens,
                "llm_calls": llm_calls_total,
                "fallback_turns": fallback_turns,
            }
            reports_by_id[cond["id"]] = cond_report
            if cp_root is not None:
                cp_payload = {
                    "dataset_file": Path(sessions_path).name,
                    "dataset_version": meta["dataset_version"],
                    "dataset_sha256": meta["dataset_sha256"],
                    "gemini_mode": gemini_mode,
                    "condition": cond_report,
                }
                (cp_root / f"cond_{cond['id']}.json").write_text(
                    json.dumps(cp_payload, indent=2),
                    encoding="utf-8",
                )
    finally:
        set_cache_manager(None)
        settings.GEMINI_API_KEY = orig_key

    ordered_reports = [reports_by_id[c["id"]] for c in ABLATION_MATRIX if c["id"] in reports_by_id]
    return {
        "dataset_file": Path(sessions_path).name,
        "dataset_version": meta["dataset_version"],
        "dataset_sha256": meta["dataset_sha256"],
        "gemini_mode": gemini_mode,
        "conditions": ordered_reports,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run 30-session A-E multi-turn & cache ablation study.")
    parser.add_argument("--sessions", default="data/benchmarks/multiturn_sessions_30.json")
    parser.add_argument("--conditions", nargs="+", default=None, help="Condition IDs to run (e.g. A B C D E)")
    parser.add_argument("--no-gemini", action="store_true")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument("--limit-sessions", type=int, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Directory for per-condition checkpoints")
    parser.add_argument("--resume", action="store_true", help="Reuse clean per-condition checkpoints from --checkpoint-dir")
    parser.add_argument("--fail-on-fallback", action="store_true", help="Abort immediately if Gemini falls back in Gemini-ON mode")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    report = run_ae_ablation_suite(
        sessions_path=args.sessions,
        conditions=args.conditions,
        gemini_enabled=not args.no_gemini,
        delay_seconds=args.delay,
        repeats=args.repeats,
        limit_sessions=args.limit_sessions,
        checkpoint_dir=args.checkpoint_dir,
        resume=args.resume,
        fail_on_fallback=args.fail_on_fallback,
    )
    print(f"Dataset: {report['dataset_file']} | Gemini={report['gemini_mode']}")
    for r in report["conditions"]:
        print(
            f"  [{r['condition_id']}] {r['name']:<24} "
            f"turn_dec={r['turn_decision_accuracy']*100:5.1f}% "
            f"turn_full={r['turn_full_accuracy']*100:5.1f}% "
            f"sess={r['full_session_accuracy']*100:5.1f}% "
            f"cache_hits={r['cache_hits']:3d} "
            f"llm={r['llm_calls']:3d} "
            f"fallbacks={r['fallback_turns']:2d} "
            f"leaks={r['cross_thread_leaks']} "
            f"p50={r['latency_p50_ms']:.1f}ms"
        )
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved A-E ablation report to: {out}")


if __name__ == "__main__":
    main()
