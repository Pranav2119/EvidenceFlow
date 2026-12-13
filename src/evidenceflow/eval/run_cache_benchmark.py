"""
run_cache_benchmark.py: Cache-ON evaluation runner for EvidenceFlow AI.

1. Flushes the cache Redis DB cleanly.
2. Runs the dev split twice with enable_cache=True (Run 1 populates cache, Run 2 hits cache).
3. Verifies 100% answer parity between Run 1 and Run 2 and reports cache-hit count & latency.
4. Verifies cross-version cache isolation (a cached PostgreSQL 14 answer is never served for PostgreSQL 16).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict

from evidenceflow.cache.redis_stores import create_redis_client
from evidenceflow.config import get_settings
from evidenceflow.eval.run_benchmark import calculate_percentiles, get_git_commit_hash, run_benchmark
from evidenceflow.graph.nodes.cache_gatekeeper import set_cache_manager
from evidenceflow.graph.workflow import run_pipeline


def run_cache_on_evaluation(
    *,
    gemini_enabled: bool = False,
    output_dir: Path = Path("baselines"),
) -> Dict[str, Any]:
    """Runs the 2-pass cache-ON dev benchmark and v14->v16 isolation check."""
    settings = get_settings()
    redis_client = create_redis_client(settings.REDIS_URL, require_redis=True)
    if redis_client is None:
        raise RuntimeError("Cache Redis instance is required for cache-ON benchmark")

    # 1. Flush cache Redis before Run 1 (leaving security Redis untouched)
    redis_client.flushdb()
    set_cache_manager(None)

    # 2. Run 1: Empty cache (cold population)
    run1 = run_benchmark(
        split="dev",
        gemini_enabled=gemini_enabled,
        repeats=1,
        delay_seconds=0.0 if not gemini_enabled else 1.5,
        verbose=True,
        enable_cache=True,
        skip_warmup=True,
    )

    # 3. Run 2: Populated Redis cache (warm hits)
    run2 = run_benchmark(
        split="dev",
        gemini_enabled=gemini_enabled,
        repeats=1,
        delay_seconds=0.0 if not gemini_enabled else 1.5,
        verbose=True,
        enable_cache=True,
        skip_warmup=True,
    )

    q1_map = {q["id"]: q for q in run1["question_results"]}
    q2_map = {q["id"]: q for q in run2["question_results"]}
    mismatches = []
    for qid, q1 in q1_map.items():
        q2 = q2_map.get(qid)
        if q2 is None:
            mismatches.append({"id": qid, "reason": "missing in run2"})
            continue
        a1 = q1["repeat_details"][0]["draft_answer"]
        a2 = q2["repeat_details"][0]["draft_answer"]
        both_abstained = bool(q1["is_abstained"]) and bool(q2["is_abstained"])
        if q1["is_abstained"] != q2["is_abstained"]:
            mismatches.append({
                "id": qid,
                "run1_abstained": q1["is_abstained"],
                "run2_abstained": q2["is_abstained"],
                "run1_answer_preview": a1[:100],
                "run2_answer_preview": a2[:100],
            })
        elif not both_abstained and a1 != a2:
            mismatches.append({
                "id": qid,
                "run1_abstained": q1["is_abstained"],
                "run2_abstained": q2["is_abstained"],
                "run1_answer_preview": a1[:100],
                "run2_answer_preview": a2[:100],
            })
        elif both_abstained and q1.get("abstention_code") != q2.get("abstention_code"):
            mismatches.append({
                "id": qid,
                "reason": "abstention_code_mismatch",
                "run1_code": q1.get("abstention_code"),
                "run2_code": q2.get("abstention_code"),
            })

    if mismatches:
        raise AssertionError(f"Cache-ON Run 1 vs Run 2 answer mismatch: {mismatches[:3]}")
    if run1["metrics"]["cache_hits_count"] != 0:
        raise AssertionError(f"Expected 0 cache hits on Run 1 after FLUSHDB, got {run1['metrics']['cache_hits_count']}")
    if run2["metrics"]["cache_hits_count"] <= 0:
        raise AssertionError("Expected >0 cache hits on Run 2")

    # 4. Cross-version isolation check: v14 cached answer must never be served for v16
    redis_client.flushdb()
    set_cache_manager(None)
    iso_query = "What is the default value of vacuum_cost_limit?"
    orig_key = settings.GEMINI_API_KEY
    try:
        if not gemini_enabled:
            settings.GEMINI_API_KEY = ""
        res_v14_cold = run_pipeline(
            query=iso_query,
            version="14",
            thread_id="cache-iso-v14-cold",
            use_postgres_checkpointer=False,
            enable_cache=True,
            enable_memory=False,
        )
        res_v16 = run_pipeline(
            query=iso_query,
            version="16",
            thread_id="cache-iso-v16",
            use_postgres_checkpointer=False,
            enable_cache=True,
            enable_memory=False,
        )
        res_v14_warm = run_pipeline(
            query=iso_query,
            version="14",
            thread_id="cache-iso-v14-warm",
            use_postgres_checkpointer=False,
            enable_cache=True,
            enable_memory=False,
        )
    finally:
        settings.GEMINI_API_KEY = orig_key

    assert not res_v14_cold.cache_hit
    assert not res_v14_cold.is_abstained and res_v14_cold.l1_passed
    assert not res_v16.cache_hit, "Cross-version violation: cached v14 answer was served for v16!"
    assert res_v14_warm.cache_hit, "Expected warm cache hit on repeat v14 query"

    v16_cits = [c.chunk_id for c in (res_v16.citations or [])]
    v14_cits = [c.chunk_id for c in (res_v14_cold.citations or [])]
    if any("pg14" in cid for cid in v16_cits):
        raise AssertionError(f"v16 response cited v14 chunks: {v16_cits}")

    output_dir.mkdir(parents=True, exist_ok=True)
    run1_path = output_dir / "phase3_dev_cache_run1_cold.json"
    run2_path = output_dir / "phase3_dev_cache_run2_warm.json"
    summary_path = output_dir / "phase3_cache_on_summary.json"

    run1_path.write_text(json.dumps(run1, indent=2), encoding="utf-8")
    run2_path.write_text(json.dumps(run2, indent=2), encoding="utf-8")

    summary = {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit_hash(),
        "model": settings.GEMINI_MODEL if gemini_enabled else "none (offline synthesizer)",
        "gemini_enabled": gemini_enabled,
        "total_questions": len(q1_map),
        "answer_parity_matches": len(q1_map) - len(mismatches),
        "answer_parity_mismatches": len(mismatches),
        "run1_cold": {
            "overall_accuracy_pct": run1["metrics"]["overall_accuracy_pct"],
            "value_accuracy_pct": run1["metrics"]["value_accuracy_pct"],
            "cache_hits_count": run1["metrics"]["cache_hits_count"],
            "latency_median_ms": run1["metrics"]["latency_median_ms"],
            "latency_p95_ms": run1["metrics"]["latency_p95_ms"],
        },
        "run2_warm": {
            "overall_accuracy_pct": run2["metrics"]["overall_accuracy_pct"],
            "value_accuracy_pct": run2["metrics"]["value_accuracy_pct"],
            "cache_hits_count": run2["metrics"]["cache_hits_count"],
            "cache_hit_rate_pct": run2["metrics"]["cache_hit_rate_pct"],
            "latency_median_ms": run2["metrics"]["latency_median_ms"],
            "latency_p95_ms": run2["metrics"]["latency_p95_ms"],
            "cache_hit_latency_median_ms": run2["metrics"]["cache_hit_latency_median_ms"],
            "cache_hit_latency_p95_ms": run2["metrics"]["cache_hit_latency_p95_ms"],
        },
        "cross_version_isolation": {
            "query": iso_query,
            "v14_cold_cache_hit": bool(res_v14_cold.cache_hit),
            "v16_after_v14_cache_hit": bool(res_v16.cache_hit),
            "v14_warm_cache_hit": bool(res_v14_warm.cache_hit),
            "v14_citations": v14_cits,
            "v16_citations": v16_cits,
            "passed": (not res_v16.cache_hit) and bool(res_v14_warm.cache_hit),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Cache-ON summary written to: {summary_path}")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 2-pass cache-ON dev benchmark and v14->v16 isolation test.")
    parser.add_argument("--gemini", action="store_true", help="Enable live Gemini (default runs offline fallback)")
    parser.add_argument("--output-dir", type=Path, default=Path("baselines"), help="Directory for output JSON files")
    args = parser.parse_args()
    run_cache_on_evaluation(gemini_enabled=args.gemini, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
