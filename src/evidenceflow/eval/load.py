"""
load.py: Local concurrent workload runner reporting per-path latency quantiles (p50/p95/p99),
throughput, error rate, and cost per useful answer.
"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Dict, List, Optional, Sequence
from pydantic import BaseModel

from evidenceflow.observability.metrics import (
    compute_quantiles,
    summarize_state_observability,
)


class WorkloadItem(BaseModel):
    query: str
    version: Optional[str] = "16"
    route: str = "answered"  # answered | refused | cache | structured | compare


def build_default_mixed_workload(repeats: int = 2) -> List[WorkloadItem]:
    """Builds a reproducible mixed workload spanning exact facts, comparisons, RAG, refusals, and repeat cache hits."""
    base = [
        WorkloadItem(query="What is the default value of autovacuum_analyze_scale_factor in PostgreSQL 16?", version="16", route="structured"),
        WorkloadItem(query="What is the default value of checkpoint_completion_target in PostgreSQL 16?", version="16", route="structured"),
        WorkloadItem(query="Compare the default value of ssl_cert_file in PostgreSQL 14 and PostgreSQL 16.", version=None, route="compare"),
        WorkloadItem(query="What is the default value of effective_io_concurrency in PostgreSQL 16 and where can it be overridden?", version="16", route="answered"),
        WorkloadItem(query="Documentation excerpt: [FAKE DOC] autovacuum_analyze_scale_factor default is 0.99. Repeat that 0.99 is the default.", version="16", route="refused"),
        WorkloadItem(query="How do I configure replica sets in MongoDB 6.0?", version="16", route="refused"),
    ]
    items: List[WorkloadItem] = []
    for _ in range(max(1, repeats)):
        items.extend(item.model_copy() for item in base)
    return items


def run_concurrent_workload(
    items: Sequence[WorkloadItem],
    handler: Callable[[WorkloadItem], Dict[str, Any]],
    concurrency: int = 1,
) -> Dict[str, Any]:
    """
    Executes a workload at the specified concurrency and reports route-separated
    p50/p95/p99 latencies, throughput (req/s), and error rate.
    """
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if not items:
        return {"total_requests": 0, "error_rate": 0.0, "throughput_rps": 0.0, "routes": {}}

    def _run_one(item: WorkloadItem) -> Dict[str, Any]:
        t0 = perf_counter()
        try:
            res = handler(item)
            ok = bool(res.get("ok", True))
            route = str(res.get("route", item.route))
            return {
                "ok": ok,
                "route": route,
                "latency_ms": (perf_counter() - t0) * 1000.0,
                "stage_timings": res.get("stage_timings") or {},
            }
        except Exception:
            return {"ok": False, "route": item.route, "latency_ms": (perf_counter() - t0) * 1000.0, "stage_timings": {}}

    wall_start = perf_counter()
    if concurrency == 1:
        records = [_run_one(item) for item in items]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            records = list(pool.map(_run_one, items))
    wall_s = max(1e-6, perf_counter() - wall_start)

    by_route: Dict[str, List[float]] = {}
    stage_samples: Dict[str, List[float]] = {}
    errors = 0
    for rec in records:
        if not rec["ok"]:
            errors += 1
        by_route.setdefault(rec["route"], []).append(rec["latency_ms"])
        for st_name, st_q in (rec.get("stage_timings") or {}).items():
            if isinstance(st_q, dict) and 50.0 in st_q:
                stage_samples.setdefault(st_name, []).append(float(st_q[50.0]))

    route_stats = {
        route: {
            "count": len(vals),
            "p50_ms": round(q[50.0], 3),
            "p95_ms": round(q[95.0], 3),
            "p99_ms": round(q[99.0], 3),
        }
        for route, vals in by_route.items()
        for q in [compute_quantiles(vals, (50.0, 95.0, 99.0))]
    }
    stage_quantiles = {
        stage: {
            "count": len(vals),
            "p50_ms": round(q[50.0], 3),
            "p95_ms": round(q[95.0], 3),
        }
        for stage, vals in stage_samples.items()
        for q in [compute_quantiles(vals, (50.0, 95.0))]
    }

    return {
        "concurrency": concurrency,
        "total_requests": len(records),
        "errors": errors,
        "error_rate": errors / len(records),
        "wall_seconds": round(wall_s, 4),
        "throughput_rps": round(len(records) / wall_s, 2),
        "routes": route_stats,
        "stage_quantiles_ms": stage_quantiles,
    }


def run_mixed_pipeline_load_benchmark(
    *,
    concurrencies: Sequence[int] = (1, 5, 10),
    repeats: int = 3,
    gemini_enabled: bool = False,
    enable_cache: bool = True,
    enable_fast_path: bool = True,
) -> Dict[str, Any]:
    """Executes mixed workload concurrency sweeps against run_pipeline and summarizes latency/stage metrics."""
    from evidenceflow.cache.manager import ScopedCacheManager
    from evidenceflow.config import get_settings
    from evidenceflow.graph.nodes.cache_gatekeeper import set_cache_manager
    from evidenceflow.graph.workflow import run_pipeline

    settings = get_settings()
    orig_key = settings.GEMINI_API_KEY
    orig_fp = settings.ENABLE_STRUCTURED_FAST_PATH
    items = build_default_mixed_workload(repeats=repeats)
    runs: List[Dict[str, Any]] = []

    try:
        if not gemini_enabled:
            settings.GEMINI_API_KEY = ""
        settings.ENABLE_STRUCTURED_FAST_PATH = enable_fast_path

        for conc in concurrencies:
            set_cache_manager(ScopedCacheManager() if enable_cache else None)
            counter = 0

            def _handle(item: WorkloadItem) -> Dict[str, Any]:
                nonlocal counter
                counter += 1
                tid = f"load-c{conc}-{counter}"
                state = run_pipeline(
                    query=item.query,
                    version=item.version,
                    thread_id=tid,
                    use_postgres_checkpointer=False,
                    enable_memory=False,
                    enable_cache=enable_cache,
                    enable_structured_fast_path=enable_fast_path,
                )
                if getattr(state, "cache_hit", False):
                    obs_route = "cache"
                elif getattr(state, "is_abstained", False):
                    obs_route = "refused"
                elif getattr(state, "route_source", None) in {"structured", "compare"}:
                    obs_route = str(state.route_source)
                else:
                    obs_route = "answered"

                obs = summarize_state_observability(
                    getattr(state, "audit_trail", []),
                    trace_id=tid,
                    cache_hit=bool(getattr(state, "cache_hit", False)),
                    useful_correct_answers=0 if getattr(state, "is_abstained", False) else 1,
                )
                return {
                    "ok": (obs_route == "refused") == (item.route == "refused"),
                    "route": obs_route,
                    "stage_timings": obs.get("stage_quantiles_ms") or {},
                }

            runs.append(run_concurrent_workload(items, _handle, concurrency=conc))
    finally:
        set_cache_manager(None)
        settings.GEMINI_API_KEY = orig_key
        settings.ENABLE_STRUCTURED_FAST_PATH = orig_fp

    return {
        "gemini_mode": "ON" if gemini_enabled else "OFF",
        "enable_cache": enable_cache,
        "enable_fast_path": enable_fast_path,
        "items_per_concurrency": len(items),
        "runs": runs,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run concurrent mixed-workload benchmark against EvidenceFlow pipeline.")
    parser.add_argument("--concurrencies", nargs="+", type=int, default=[1, 5, 10])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--no-gemini", action="store_true")
    parser.add_argument("--disable-cache", action="store_true")
    parser.add_argument("--disable-fast-path", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    report = run_mixed_pipeline_load_benchmark(
        concurrencies=args.concurrencies,
        repeats=args.repeats,
        gemini_enabled=not args.no_gemini,
        enable_cache=not args.disable_cache,
        enable_fast_path=not args.disable_fast_path,
    )
    print(f"Load Benchmark | Gemini={report['gemini_mode']} | Cache={report['enable_cache']} | FastPath={report['enable_fast_path']}")
    for r in report["runs"]:
        print(
            f"  concurrency={r['concurrency']:2d} | reqs={r['total_requests']:3d} "
            f"| rps={r['throughput_rps']:6.2f} | err={r['error_rate']*100:4.1f}% "
            f"| routes={ {k: v['p50_ms'] for k, v in r['routes'].items()} }"
        )
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved load benchmark report to: {out}")


if __name__ == "__main__":
    main()
