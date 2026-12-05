"""
load.py: Local concurrent workload runner reporting per-path latency quantiles (p50/p95/p99),
throughput, error rate, and cost per useful answer.
"""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from typing import Any, Callable, Dict, List, Sequence
from pydantic import BaseModel

from evidenceflow.observability.metrics import compute_quantiles


class WorkloadItem(BaseModel):
    query: str
    route: str = "answered"  # answered | refused | cache | structured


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
            return {"ok": ok, "route": route, "latency_ms": (perf_counter() - t0) * 1000.0}
        except Exception:
            return {"ok": False, "route": item.route, "latency_ms": (perf_counter() - t0) * 1000.0}

    wall_start = perf_counter()
    if concurrency == 1:
        records = [_run_one(item) for item in items]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            records = list(pool.map(_run_one, items))
    wall_s = max(1e-6, perf_counter() - wall_start)

    by_route: Dict[str, List[float]] = {}
    errors = 0
    for rec in records:
        if not rec["ok"]:
            errors += 1
        by_route.setdefault(rec["route"], []).append(rec["latency_ms"])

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

    return {
        "concurrency": concurrency,
        "total_requests": len(records),
        "errors": errors,
        "error_rate": errors / len(records),
        "wall_seconds": round(wall_s, 4),
        "throughput_rps": round(len(records) / wall_s, 2),
        "routes": route_stats,
    }
