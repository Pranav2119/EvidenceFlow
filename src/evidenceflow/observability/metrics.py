"""
metrics.py: Monotonic stage timing helper, complete model-call token/cost accounting,
and latency/cost summary helpers.
"""

from contextlib import contextmanager
import logging
import math
from time import perf_counter_ns
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional, Sequence
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class StageTimingRecord(BaseModel):
    stage: str
    status: Literal["ok", "error"]
    latency_ms: float = Field(ge=0.0)


@contextmanager
def timed(stage: str, record: Callable[[str, str, float], None]) -> Iterator[None]:
    """
    Measures monotonic stage elapsed time in milliseconds.
    Recorder exceptions are logged and never mask the underlying operation's result or error.
    """
    started = perf_counter_ns()
    status = "ok"
    try:
        yield
    except BaseException:
        status = "error"
        raise
    finally:
        elapsed_ms = (perf_counter_ns() - started) / 1e6
        try:
            record(stage, status, elapsed_ms)
        except Exception as rec_err:
            logger.debug("Stage timing recorder failed for '%s': %s", stage, rec_err)


class PricingSchedule(BaseModel):
    """Per-million-token pricing schedule keyed by model revision."""

    pricing_revision: str
    input_usd_per_1m: float = Field(ge=0.0)
    output_usd_per_1m: float = Field(ge=0.0)
    cached_input_usd_per_1m: Optional[float] = Field(default=None, ge=0.0)


class ModelUsageRecord(BaseModel):
    """Complete per-attempt LLM/embedding call instrumentation record."""

    trace_id: str
    node: str
    provider: str
    model: str
    input_tokens: Optional[int] = Field(default=None, ge=0)
    output_tokens: Optional[int] = Field(default=None, ge=0)
    cached_input_tokens: Optional[int] = Field(default=None, ge=0)
    retry_count: int = Field(default=0, ge=0)
    latency_ms: float = Field(ge=0.0)
    estimated_cost_usd: Optional[float] = None
    pricing_revision: Optional[str] = None
    usage_source: Literal["provider", "unknown", "none"] = "unknown"
    cache_hit: bool = False
    status: Literal["ok", "error"] = "ok"


def compute_usage_cost(
    record: ModelUsageRecord,
    pricing: Optional[PricingSchedule],
) -> ModelUsageRecord:
    """
    Computes estimated_cost_usd only when pricing and provider token counts exist.
    Never treats unknown token counts as zero cost.
    """
    if record.cache_hit or record.usage_source == "none":
        return record.model_copy(
            update={
                "estimated_cost_usd": 0.0,
                "pricing_revision": pricing.pricing_revision if pricing else record.pricing_revision,
            }
        )
    if pricing is None or record.input_tokens is None or record.output_tokens is None:
        return record.model_copy(update={"estimated_cost_usd": None})

    cached_tok = record.cached_input_tokens or 0
    uncached_in = max(0, record.input_tokens - cached_tok)
    cached_rate = pricing.cached_input_usd_per_1m if pricing.cached_input_usd_per_1m is not None else pricing.input_usd_per_1m
    cost = (
        (uncached_in / 1_000_000.0) * pricing.input_usd_per_1m
        + (cached_tok / 1_000_000.0) * cached_rate
        + (record.output_tokens / 1_000_000.0) * pricing.output_usd_per_1m
    )
    return record.model_copy(
        update={
            "estimated_cost_usd": round(cost, 8),
            "pricing_revision": pricing.pricing_revision,
        }
    )


def compute_quantiles(values: Sequence[float], quantiles: Sequence[float] = (50.0, 95.0, 99.0)) -> Dict[float, float]:
    """Computes linear-interpolated percentiles for a sequence of timings."""
    if not values:
        return {q: 0.0 for q in quantiles}
    ordered = sorted(values)
    out: Dict[float, float] = {}
    for q in quantiles:
        k = (len(ordered) - 1) * (q / 100.0)
        lo = math.floor(k)
        hi = math.ceil(k)
        if lo == hi:
            out[q] = float(ordered[int(k)])
        else:
            out[q] = float(ordered[int(lo)] * (hi - k) + ordered[int(hi)] * (k - lo))
    return out


def summarize_trace_metrics(
    usage_records: Sequence[ModelUsageRecord],
    stage_timings: Sequence[StageTimingRecord],
    useful_correct_answers: int,
) -> Dict[str, object]:
    """Aggregates call coverage, attributable cost per useful answer, and per-stage quantiles."""
    known_costs = [r.estimated_cost_usd for r in usage_records if r.estimated_cost_usd is not None]
    unknown_usage_calls = sum(1 for r in usage_records if r.usage_source == "unknown" and not r.cache_hit)
    total_cost = sum(known_costs) if len(known_costs) == len(usage_records) else None
    cost_per_useful = (
        (total_cost / useful_correct_answers)
        if (total_cost is not None and useful_correct_answers > 0)
        else None
    )

    by_stage: Dict[str, List[float]] = {}
    for rec in stage_timings:
        by_stage.setdefault(rec.stage, []).append(rec.latency_ms)

    stage_quantiles = {
        stage: compute_quantiles(vals, (50.0, 95.0, 99.0))
        for stage, vals in by_stage.items()
    }

    return {
        "total_model_calls": len(usage_records),
        "distinct_traces": len({r.trace_id for r in usage_records}),
        "unknown_usage_calls": unknown_usage_calls,
        "total_known_cost_usd": sum(known_costs),
        "total_cost_complete_usd": total_cost,
        "cost_per_useful_answer_usd": cost_per_useful,
        "stage_quantiles_ms": stage_quantiles,
    }


def summarize_state_observability(
    audit_trail: Sequence[Dict[str, Any]],
    *,
    trace_id: str = "trace",
    cache_hit: bool = False,
    useful_correct_answers: int = 0,
    pricing: Optional[PricingSchedule] = None,
) -> Dict[str, object]:
    """
    Converts workflow audit_trail entries into StageTimingRecord and ModelUsageRecord
    objects and returns summarize_trace_metrics output without defaulting unknown tokens to 0.
    """
    stage_timings: List[StageTimingRecord] = []
    usage_records: List[ModelUsageRecord] = []

    for step in audit_trail:
        if not isinstance(step, dict):
            continue
        stage = str(step.get("node") or "unknown")
        lat = step.get("latency_ms")
        if isinstance(lat, (int, float)) and not isinstance(lat, bool) and lat >= 0.0:
            st_status: Literal["ok", "error"] = "error" if step.get("llm_status") == "error" else "ok"
            stage_timings.append(StageTimingRecord(stage=stage, status=st_status, latency_ms=float(lat)))

        usage_source = step.get("usage_source")
        if usage_source in {"provider", "unknown"}:
            in_tok = step.get("prompt_tokens") if "prompt_tokens" in step else None
            out_tok = step.get("candidate_tokens") if "candidate_tokens" in step else None
            rec = ModelUsageRecord(
                trace_id=trace_id,
                node=stage,
                provider=str(step.get("provider") or "google"),
                model=str(step.get("model") or "unknown"),
                input_tokens=int(in_tok) if isinstance(in_tok, int) and not isinstance(in_tok, bool) else None,
                output_tokens=int(out_tok) if isinstance(out_tok, int) and not isinstance(out_tok, bool) else None,
                retry_count=int(step.get("retry_count") or 0),
                latency_ms=float(lat) if isinstance(lat, (int, float)) and lat >= 0.0 else 0.0,
                usage_source=usage_source,
                cache_hit=False,
                status="error" if step.get("llm_status") == "error" else "ok",
            )
            usage_records.append(compute_usage_cost(rec, pricing))

    if cache_hit and not usage_records:
        usage_records.append(
            compute_usage_cost(
                ModelUsageRecord(
                    trace_id=trace_id,
                    node="cache_gatekeeper",
                    provider="none",
                    model="cache",
                    input_tokens=0,
                    output_tokens=0,
                    latency_ms=0.0,
                    usage_source="none",
                    cache_hit=True,
                    status="ok",
                ),
                pricing,
            )
        )

    return summarize_trace_metrics(usage_records, stage_timings, useful_correct_answers=useful_correct_answers)
