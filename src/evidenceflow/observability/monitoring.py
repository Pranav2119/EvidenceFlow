"""
monitoring.py: Live Prometheus /metrics registry, Redis-backed daily LLM budget cap,
and webhook / Sentry error alerting for EvidenceFlow AI.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse
import uuid

import httpx

from evidenceflow.observability.logging import redact_sensitive_value
from evidenceflow.observability.metrics import PricingSchedule, compute_quantiles, summarize_state_observability

logger = logging.getLogger(__name__)

# Official paid list rates (USD per 1M tokens) as of Dec 2026
MODEL_PRICING_USD_PER_1M: Dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
}


def get_model_pricing(
    model_name: str,
    *,
    input_override: Optional[float] = None,
    output_override: Optional[float] = None,
) -> PricingSchedule:
    """Builds a PricingSchedule using explicit rates when configured or official model defaults."""
    clean_name = (model_name or "gemini-3.5-flash-lite").strip().removeprefix("models/").lower()
    default_in, default_out = MODEL_PRICING_USD_PER_1M.get(clean_name, (0.30, 2.50))
    in_rate = float(input_override) if input_override is not None else default_in
    out_rate = float(output_override) if output_override is not None else default_out
    return PricingSchedule(
        pricing_revision=f"{clean_name}:2026-12",
        input_usd_per_1m=in_rate,
        output_usd_per_1m=out_rate,
    )


def _utc_day_key() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class DailyBudgetExceededError(RuntimeError):
    """Raised when accumulated daily LLM spend reaches or exceeds DAILY_LLM_BUDGET_USD."""

    def __init__(self, spent_usd: float, limit_usd: float) -> None:
        self.spent_usd = spent_usd
        self.limit_usd = limit_usd
        super().__init__(f"Daily LLM budget cap exceeded (${spent_usd:.6f} >= ${limit_usd:.2f}).")


class DailyBudgetTracker:
    """
    Tracks daily USD LLM spend in Redis (with in-memory fallback) and enforces DAILY_LLM_BUDGET_USD.
    A limit <= 0.0 disables budget enforcement while still tracking daily spend.
    """

    def __init__(
        self,
        *,
        limit_usd: float = 5.0,
        redis_client: Optional[Any] = None,
        prefix: str = "evidenceflow:budget",
    ) -> None:
        self.limit_usd = float(limit_usd)
        self._redis = redis_client
        self._prefix = prefix
        self._lock = threading.RLock()
        self._local_spend: Dict[str, float] = {}

    def _key(self, day: Optional[str] = None) -> str:
        return f"{self._prefix}:{day or _utc_day_key()}"

    def get_daily_spend(self, day: Optional[str] = None) -> float:
        day_str = day or _utc_day_key()
        if self._redis is not None:
            try:
                raw = self._redis.get(self._key(day_str))
                if raw is not None:
                    return float(raw)
                return 0.0
            except Exception as exc:
                logger.warning("Redis budget read degraded (%s); using local tracker.", exc)
        with self._lock:
            return float(self._local_spend.get(day_str, 0.0))

    def record_spend(self, amount_usd: float, day: Optional[str] = None) -> float:
        """Adds positive USD spend to the current UTC day bucket and returns updated total."""
        delta = max(0.0, float(amount_usd))
        day_str = day or _utc_day_key()
        if delta <= 0.0:
            return self.get_daily_spend(day_str)

        if self._redis is not None:
            try:
                rkey = self._key(day_str)
                new_total = float(self._redis.incrbyfloat(rkey, delta))
                if self._redis.ttl(rkey) < 0:
                    self._redis.expire(rkey, 172800)  # 48h retention
                with self._lock:
                    self._local_spend[day_str] = new_total
                return new_total
            except Exception as exc:
                logger.warning("Redis budget increment degraded (%s); using local tracker.", exc)

        with self._lock:
            new_total = self._local_spend.get(day_str, 0.0) + delta
            self._local_spend[day_str] = new_total
            return new_total

    def check_budget(self, day: Optional[str] = None) -> float:
        """Returns current daily spend, raising DailyBudgetExceededError if cap is reached."""
        spent = self.get_daily_spend(day)
        if self.limit_usd > 0.0 and spent >= self.limit_usd:
            raise DailyBudgetExceededError(spent_usd=spent, limit_usd=self.limit_usd)
        return spent


class DailyLiveQueryCapExceededError(RuntimeError):
    """Raised in demo mode when daily live Gemini query count reaches DEMO_DAILY_QUERY_CAP."""

    def __init__(self, count: int, cap: int) -> None:
        self.count = count
        self.cap = cap
        super().__init__(
            f"Daily live Gemini demo query cap reached ({count}/{cap}). Cached answers remain available."
        )


class DailyLiveQueryCapTracker:
    """
    Tracks daily live Gemini query count in redis-security (with in-memory fallback)
    and enforces DEMO_DAILY_QUERY_CAP while allowing cached responses to continue serving.
    """

    def __init__(
        self,
        *,
        cap: int = 150,
        redis_client: Optional[Any] = None,
        prefix: str = "evidenceflow:demo_daily_queries",
    ) -> None:
        self.cap = max(0, int(cap))
        self._redis = redis_client
        self._prefix = prefix
        self._lock = threading.RLock()
        self._local_counts: Dict[str, int] = {}

    def _key(self, day: Optional[str] = None) -> str:
        return f"{self._prefix}:{day or _utc_day_key()}"

    def get_count(self, day: Optional[str] = None) -> int:
        day_str = day or _utc_day_key()
        if self._redis is not None:
            try:
                raw = self._redis.get(self._key(day_str))
                return int(raw) if raw is not None else 0
            except Exception as exc:
                logger.warning("Redis demo query cap read degraded (%s); using local tracker.", exc)
        with self._lock:
            return int(self._local_counts.get(day_str, 0))

    def increment(self, amount: int = 1, day: Optional[str] = None) -> int:
        delta = max(0, int(amount))
        day_str = day or _utc_day_key()
        if delta <= 0:
            return self.get_count(day_str)

        if self._redis is not None:
            try:
                rkey = self._key(day_str)
                new_total = int(self._redis.incrby(rkey, delta))
                if self._redis.ttl(rkey) < 0:
                    self._redis.expire(rkey, 172800)  # 48h retention
                with self._lock:
                    self._local_counts[day_str] = new_total
                return new_total
            except Exception as exc:
                logger.warning("Redis demo query cap increment degraded (%s); using local tracker.", exc)

        with self._lock:
            new_total = self._local_counts.get(day_str, 0) + delta
            self._local_counts[day_str] = new_total
            return new_total

    def is_exceeded(self, day: Optional[str] = None) -> bool:
        if self.cap <= 0:
            return False
        return self.get_count(day) >= self.cap

    def check_cap(self, day: Optional[str] = None) -> int:
        count = self.get_count(day)
        if self.cap > 0 and count >= self.cap:
            raise DailyLiveQueryCapExceededError(count=count, cap=self.cap)
        return count


class DailyGeminiCallCapExceededError(RuntimeError):
    """Raised in demo mode when daily live Gemini API call count reaches DEMO_DAILY_GEMINI_CALL_CAP."""

    def __init__(self, count: int, cap: int) -> None:
        self.count = count
        self.cap = cap
        super().__init__(
            f"Daily live Gemini API call cap reached ({count}/{cap}). Cached answers remain available."
        )


class DailyGeminiCallCapTracker(DailyLiveQueryCapTracker):
    """
    Tracks daily live Gemini API call count (including multi-node calls and retries) in redis-security
    and enforces DEMO_DAILY_GEMINI_CALL_CAP while allowing cached responses to continue serving.
    """

    def __init__(
        self,
        *,
        cap: int = 200,
        redis_client: Optional[Any] = None,
        prefix: str = "evidenceflow:demo_daily_gemini_calls",
    ) -> None:
        super().__init__(cap=cap, redis_client=redis_client, prefix=prefix)

    def check_cap(self, day: Optional[str] = None) -> int:
        count = self.get_count(day)
        if self.cap > 0 and count >= self.cap:
            raise DailyGeminiCallCapExceededError(count=count, cap=self.cap)
        return count


class AlertDispatcher:
    """
    Dispatches error and budget-cap alerts to a webhook URL and/or Sentry DSN.
    Failures in alerting are logged and never break caller execution.
    """

    def __init__(
        self,
        *,
        webhook_url: str = "",
        sentry_dsn: str = "",
        environment: str = "development",
        timeout_seconds: float = 2.0,
        cooldown_seconds: float = 300.0,
        clock: Optional[Callable[[], float]] = None,
        http_post: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.webhook_url = (webhook_url or "").strip()
        self.sentry_dsn = (sentry_dsn or "").strip()
        self.environment = environment
        self.timeout_seconds = float(timeout_seconds)
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._clock = clock or time.monotonic
        self._http_post = http_post or httpx.post
        self._cooldown_lock = threading.RLock()
        self._last_sent_at: Dict[str, float] = {}

    def is_configured(self) -> bool:
        return bool(self.webhook_url or self.sentry_dsn)

    def _send_sentry_event(self, payload: Dict[str, Any]) -> bool:
        parsed = urlparse(self.sentry_dsn)
        public_key = parsed.username
        project_id = parsed.path.strip("/").split("/")[-1] if parsed.path else ""
        if not parsed.scheme or not parsed.hostname or not public_key or not project_id:
            logger.warning("Invalid SENTRY_DSN format; skipping Sentry alert.")
            return False

        port_part = f":{parsed.port}" if parsed.port else ""
        envelope_url = f"{parsed.scheme}://{parsed.hostname}{port_part}/api/{project_id}/envelope/"
        event_id = uuid.uuid4().hex
        now_iso = datetime.now(timezone.utc).isoformat()
        header = json.dumps({"event_id": event_id, "sent_at": now_iso})
        item_header = json.dumps({"type": "event"})
        event_body = json.dumps({
            "event_id": event_id,
            "timestamp": now_iso,
            "platform": "python",
            "level": "error" if payload.get("severity") == "error" else "warning",
            "environment": self.environment,
            "logger": "evidenceflow.api",
            "message": {"formatted": f"[{payload.get('event')}] {payload.get('message')}"},
            "extra": payload,
        })
        envelope = f"{header}\n{item_header}\n{event_body}\n"
        auth_header = (
            f"Sentry sentry_version=7, sentry_client=evidenceflow/0.2, "
            f"sentry_key={public_key}"
        )
        self._http_post(
            envelope_url,
            content=envelope,
            headers={"Content-Type": "application/x-sentry-envelope", "X-Sentry-Auth": auth_header},
            timeout=self.timeout_seconds,
        )
        return True

    def send_alert(
        self,
        *,
        event: str,
        message: str,
        severity: str = "error",
        details: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, bool]:
        """Dispatches a redacted alert payload with per-event cooldown deduplication."""
        if not self.is_configured():
            return {"webhook_sent": False, "sentry_sent": False}

        with self._cooldown_lock:
            now = float(self._clock())
            last_sent = self._last_sent_at.get(event)
            if self.cooldown_seconds > 0.0 and last_sent is not None and (now - last_sent) < self.cooldown_seconds:
                logger.info("Suppressing duplicate '%s' alert during %.0fs cooldown.", event, self.cooldown_seconds)
                return {"webhook_sent": False, "sentry_sent": False, "suppressed_by_cooldown": True}
            self._last_sent_at[event] = now

        safe_message = str(redact_sensitive_value(str(message or ""), redact_query_fields=True))
        safe_details = redact_sensitive_value(dict(details or {}), redact_query_fields=True)
        payload = {
            "event": event,
            "severity": severity,
            "environment": self.environment,
            "message": safe_message,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "details": safe_details,
        }
        results = {"webhook_sent": False, "sentry_sent": False}

        if self.webhook_url:
            try:
                self._http_post(
                    self.webhook_url,
                    json={
                        "text": f"[EvidenceFlow:{self.environment}] {event}: {safe_message}",
                        **payload,
                    },
                    timeout=self.timeout_seconds,
                )
                results["webhook_sent"] = True
            except Exception as exc:
                logger.warning("Webhook alert delivery failed for '%s': %s", event, exc)

        if self.sentry_dsn:
            try:
                results["sentry_sent"] = self._send_sentry_event(payload)
            except Exception as exc:
                logger.warning("Sentry alert delivery failed for '%s': %s", event, exc)

        return results


_HOOK_LOCK = threading.RLock()
_GLOBAL_ALERTER: Optional[AlertDispatcher] = None
_GLOBAL_METRICS: Optional["ObservabilityRegistry"] = None


def set_global_alert_hook(
    alerter: Optional[AlertDispatcher],
    metrics_registry: Optional["ObservabilityRegistry"] = None,
) -> None:
    """Registers the active AlertDispatcher and ObservabilityRegistry for runtime modules."""
    global _GLOBAL_ALERTER, _GLOBAL_METRICS
    with _HOOK_LOCK:
        _GLOBAL_ALERTER = alerter
        _GLOBAL_METRICS = metrics_registry


def emit_alert(
    *,
    event: str,
    message: str,
    severity: str = "error",
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Dispatches an alert through the registered runtime dispatcher and updates alert counters."""
    with _HOOK_LOCK:
        alerter = _GLOBAL_ALERTER
        reg = _GLOBAL_METRICS
    if alerter is None or not alerter.is_configured():
        return {"webhook_sent": False, "sentry_sent": False}
    res = alerter.send_alert(event=event, message=message, severity=severity, details=details)
    if reg is not None and (res.get("webhook_sent") or res.get("sentry_sent")):
        reg.record_alert(event)
    return res


class ObservabilityRegistry:
    """Thread-safe live metrics collector rendered in Prometheus text or JSON format."""

    def __init__(self, *, max_latency_samples: int = 2000) -> None:
        self._lock = threading.RLock()
        self._max_samples = max_latency_samples
        self._request_counts: Dict[tuple[str, str, str], int] = {}
        self._request_latencies_ms: List[float] = []
        self._stage_latencies_ms: Dict[str, List[float]] = {}
        self._cache_hits = 0
        self._cache_misses = 0
        self._llm_calls: Dict[tuple[str, str, str], int] = {}
        self._llm_input_tokens = 0
        self._llm_output_tokens = 0
        self._llm_cost_usd_total = 0.0
        self._alerts_sent: Dict[str, int] = {}
        self._started_at = time.time()

    def record_query_observability(
        self,
        *,
        endpoint: str,
        status_code: int,
        outcome: str,
        latency_ms: float,
        audit_trail: List[Dict[str, Any]],
        cache_hit: bool,
        is_abstained: bool,
        pricing: Optional[PricingSchedule] = None,
        trace_id: str = "trace",
    ) -> Dict[str, Any]:
        """Computes per-request stage latencies and LLM cost via metrics.py and updates counters."""
        useful = 1 if (not is_abstained) else 0
        obs = summarize_state_observability(
            audit_trail,
            trace_id=trace_id,
            cache_hit=cache_hit,
            useful_correct_answers=useful,
            pricing=pricing,
        )
        req_cost = float(obs.get("total_known_cost_usd") or 0.0)
        stage_quantiles = obs.get("stage_quantiles_ms") or {}

        with self._lock:
            key = (endpoint, str(status_code), outcome)
            self._request_counts[key] = self._request_counts.get(key, 0) + 1
            self._request_latencies_ms.append(float(latency_ms))
            if len(self._request_latencies_ms) > self._max_samples:
                self._request_latencies_ms = self._request_latencies_ms[-self._max_samples :]

            if cache_hit:
                self._cache_hits += 1
            elif outcome not in {"budget_exceeded", "error", "rate_limited"}:
                self._cache_misses += 1

            for step in audit_trail:
                if not isinstance(step, dict):
                    continue
                node = str(step.get("node") or "unknown")
                lat = step.get("latency_ms")
                if isinstance(lat, (int, float)) and not isinstance(lat, bool) and lat >= 0.0:
                    arr = self._stage_latencies_ms.setdefault(node, [])
                    arr.append(float(lat))
                    if len(arr) > self._max_samples:
                        self._stage_latencies_ms[node] = arr[-self._max_samples :]

                if step.get("usage_source") in {"provider", "unknown"}:
                    model = str(step.get("model") or "unknown")
                    llm_st = str(step.get("llm_status") or "ok")
                    lkey = (node, model, llm_st)
                    self._llm_calls[lkey] = self._llm_calls.get(lkey, 0) + 1
                    in_tok = step.get("prompt_tokens")
                    out_tok = step.get("candidate_tokens")
                    if isinstance(in_tok, int) and not isinstance(in_tok, bool):
                        self._llm_input_tokens += max(0, in_tok)
                    if isinstance(out_tok, int) and not isinstance(out_tok, bool):
                        self._llm_output_tokens += max(0, out_tok)

            self._llm_cost_usd_total += req_cost

        return {
            "request_cost_usd": round(req_cost, 8),
            "total_model_calls": obs.get("total_model_calls", 0),
            "unknown_usage_calls": obs.get("unknown_usage_calls", 0),
            "stage_quantiles_ms": stage_quantiles,
        }

    def record_non_pipeline_request(self, *, endpoint: str, status_code: int, outcome: str, latency_ms: float = 0.0) -> None:
        with self._lock:
            key = (endpoint, str(status_code), outcome)
            self._request_counts[key] = self._request_counts.get(key, 0) + 1
            if latency_ms > 0.0:
                self._request_latencies_ms.append(float(latency_ms))
                if len(self._request_latencies_ms) > self._max_samples:
                    self._request_latencies_ms = self._request_latencies_ms[-self._max_samples :]

    def record_alert(self, event: str) -> None:
        with self._lock:
            self._alerts_sent[event] = self._alerts_sent.get(event, 0) + 1

    def snapshot(self, *, daily_spend_usd: float = 0.0, daily_budget_usd: float = 0.0) -> Dict[str, Any]:
        with self._lock:
            req_q = compute_quantiles(self._request_latencies_ms, (50.0, 95.0, 99.0))
            stage_q = {
                stage: {f"p{int(k)}": round(v, 3) for k, v in compute_quantiles(vals, (50.0, 95.0, 99.0)).items()}
                for stage, vals in self._stage_latencies_ms.items()
            }
            return {
                "uptime_seconds": round(time.time() - self._started_at, 2),
                "requests_total": sum(self._request_counts.values()),
                "requests_by_status_outcome": {
                    f"{ep}:{code}:{out}": cnt for (ep, code, out), cnt in self._request_counts.items()
                },
                "request_latency_ms": {f"p{int(k)}": round(v, 3) for k, v in req_q.items()},
                "stage_latency_ms": stage_q,
                "cache_hits_total": self._cache_hits,
                "cache_misses_total": self._cache_misses,
                "llm_calls_total": sum(self._llm_calls.values()),
                "llm_input_tokens_total": self._llm_input_tokens,
                "llm_output_tokens_total": self._llm_output_tokens,
                "llm_cost_usd_total": round(self._llm_cost_usd_total, 8),
                "daily_llm_spend_usd": round(daily_spend_usd, 8),
                "daily_llm_budget_usd": round(daily_budget_usd, 4),
                "alerts_sent": dict(self._alerts_sent),
            }

    def render_prometheus(self, *, daily_spend_usd: float = 0.0, daily_budget_usd: float = 0.0) -> str:
        with self._lock:
            lines: List[str] = [
                "# HELP evidenceflow_requests_total Total API requests partitioned by endpoint, status_code, and outcome.",
                "# TYPE evidenceflow_requests_total counter",
            ]
            for (ep, code, out), cnt in sorted(self._request_counts.items()):
                lines.append(
                    f'evidenceflow_requests_total{{endpoint="{ep}",status_code="{code}",outcome="{out}"}} {cnt}'
                )

            req_q = compute_quantiles(self._request_latencies_ms, (50.0, 95.0, 99.0))
            lines.extend([
                "# HELP evidenceflow_request_latency_ms Request latency quantiles in milliseconds.",
                "# TYPE evidenceflow_request_latency_ms gauge",
                f'evidenceflow_request_latency_ms{{quantile="0.50"}} {req_q[50.0]:.3f}',
                f'evidenceflow_request_latency_ms{{quantile="0.95"}} {req_q[95.0]:.3f}',
                f'evidenceflow_request_latency_ms{{quantile="0.99"}} {req_q[99.0]:.3f}',
                "# HELP evidenceflow_stage_latency_ms Per-node pipeline stage latency quantiles in milliseconds.",
                "# TYPE evidenceflow_stage_latency_ms gauge",
            ])
            for stage, vals in sorted(self._stage_latencies_ms.items()):
                sq = compute_quantiles(vals, (50.0, 95.0, 99.0))
                lines.append(f'evidenceflow_stage_latency_ms{{stage="{stage}",quantile="0.50"}} {sq[50.0]:.3f}')
                lines.append(f'evidenceflow_stage_latency_ms{{stage="{stage}",quantile="0.95"}} {sq[95.0]:.3f}')

            lines.extend([
                "# HELP evidenceflow_cache_hits_total Total validated cache hits.",
                "# TYPE evidenceflow_cache_hits_total counter",
                f"evidenceflow_cache_hits_total {self._cache_hits}",
                "# HELP evidenceflow_cache_misses_total Total cache misses.",
                "# TYPE evidenceflow_cache_misses_total counter",
                f"evidenceflow_cache_misses_total {self._cache_misses}",
                "# HELP evidenceflow_llm_calls_total Total LLM calls attempted.",
                "# TYPE evidenceflow_llm_calls_total counter",
            ])
            for (node, model, st), cnt in sorted(self._llm_calls.items()):
                lines.append(f'evidenceflow_llm_calls_total{{node="{node}",model="{model}",status="{st}"}} {cnt}')

            lines.extend([
                "# HELP evidenceflow_llm_tokens_total Total provider tokens consumed.",
                "# TYPE evidenceflow_llm_tokens_total counter",
                f'evidenceflow_llm_tokens_total{{type="input"}} {self._llm_input_tokens}',
                f'evidenceflow_llm_tokens_total{{type="output"}} {self._llm_output_tokens}',
                "# HELP evidenceflow_llm_cost_usd_total Total cumulative estimated LLM cost in USD.",
                "# TYPE evidenceflow_llm_cost_usd_total counter",
                f"evidenceflow_llm_cost_usd_total {self._llm_cost_usd_total:.8f}",
                "# HELP evidenceflow_daily_llm_spend_usd Current UTC day estimated LLM spend in USD.",
                "# TYPE evidenceflow_daily_llm_spend_usd gauge",
                f"evidenceflow_daily_llm_spend_usd {daily_spend_usd:.8f}",
                "# HELP evidenceflow_daily_llm_budget_usd Configured daily LLM budget cap in USD (0 = disabled).",
                "# TYPE evidenceflow_daily_llm_budget_usd gauge",
                f"evidenceflow_daily_llm_budget_usd {daily_budget_usd:.4f}",
                "# HELP evidenceflow_alerts_sent_total Total error and budget alerts dispatched.",
                "# TYPE evidenceflow_alerts_sent_total counter",
            ])
            for ev, cnt in sorted(self._alerts_sent.items()):
                lines.append(f'evidenceflow_alerts_sent_total{{event="{ev}"}} {cnt}')

            return "\n".join(lines) + "\n"
