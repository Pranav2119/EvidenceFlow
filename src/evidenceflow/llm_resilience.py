"""
llm_resilience.py: Shared timeout, retry/backoff, and circuit-breaker wrapper
for Gemini generate_content calls across answer_writer, contradiction, and judge.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import logging
import threading
import time
from typing import Any, Callable, Iterator, Optional

import httpx

from evidenceflow.observability.monitoring import emit_alert

logger = logging.getLogger(__name__)


@dataclass
class LLMCallResult:
    """Structured outcome of a guarded Gemini generate_content invocation."""

    ok: bool
    response: Optional[Any] = None
    circuit_open: bool = False
    timed_out: bool = False
    attempts: int = 0
    retry_count: int = 0
    pure_api_latency_ms: float = 0.0
    sleep_duration_ms: float = 0.0
    error: Optional[str] = None
    circuit_state: str = "closed"


class CircuitBreaker:
    """
    Thread-safe circuit breaker for LLM API calls.
    Transitions:
      - closed -> open when consecutive failures >= failure_threshold
      - open -> half_open after cooldown_seconds elapse (permits one probe request)
      - half_open -> closed on success, or open on failure
    """

    def __init__(
        self,
        failure_threshold: int = 3,
        cooldown_seconds: float = 60.0,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self._lock = threading.RLock()
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_seconds = max(0.01, float(cooldown_seconds))
        self._clock = clock
        self._state: str = "closed"
        self._failure_count: int = 0
        self._opened_at: Optional[float] = None
        self._half_open_in_flight: bool = False

    def _now(self) -> float:
        return self._clock() if self._clock is not None else time.monotonic()

    def configure(self, failure_threshold: int, cooldown_seconds: float) -> None:
        """Updates thresholds from current settings without resetting active state."""
        with self._lock:
            self.failure_threshold = max(1, int(failure_threshold))
            self.cooldown_seconds = max(0.01, float(cooldown_seconds))

    def allow_request(self) -> bool:
        """Returns True if an API request should be attempted; False if short-circuited."""
        with self._lock:
            if self._state == "closed":
                return True
            if self._state == "open":
                elapsed = self._now() - (self._opened_at or 0.0)
                if elapsed >= self.cooldown_seconds:
                    self._state = "half_open"
                    self._half_open_in_flight = True
                    logger.info("Gemini circuit breaker entering half-open state for probe request.")
                    return True
                return False
            # half_open: allow only one concurrent probe request
            if not self._half_open_in_flight:
                self._half_open_in_flight = True
                return True
            return False

    def record_success(self) -> None:
        """Marks a successful request, closing the circuit and resetting failures."""
        with self._lock:
            self._state = "closed"
            self._failure_count = 0
            self._opened_at = None
            self._half_open_in_flight = False

    def record_failure(self) -> None:
        """Marks a failed request, opening the circuit when threshold is reached."""
        with self._lock:
            self._half_open_in_flight = False
            if self._state == "half_open":
                self._state = "open"
                self._opened_at = self._now()
                self._failure_count = self.failure_threshold
                logger.warning(
                    "Gemini circuit breaker probe failed; reopening for %.1fs cooldown.",
                    self.cooldown_seconds,
                )
                return

            self._failure_count += 1
            if self._failure_count >= self.failure_threshold:
                self._state = "open"
                self._opened_at = self._now()
                logger.warning(
                    "Gemini circuit breaker opened after %d consecutive failures (cooldown %.1fs).",
                    self._failure_count,
                    self.cooldown_seconds,
                )

    def reset(self) -> None:
        """Resets breaker state to closed with zero failures."""
        with self._lock:
            self._state = "closed"
            self._failure_count = 0
            self._opened_at = None
            self._half_open_in_flight = False

    @property
    def state(self) -> str:
        with self._lock:
            if self._state == "open" and (self._now() - (self._opened_at or 0.0)) >= self.cooldown_seconds:
                return "half_open"
            return self._state

    @property
    def failure_count(self) -> int:
        with self._lock:
            return self._failure_count


_shared_breaker = CircuitBreaker()


def get_gemini_circuit_breaker() -> CircuitBreaker:
    """Returns the shared process-wide Gemini CircuitBreaker instance."""
    return _shared_breaker


def reset_gemini_circuit_breaker() -> None:
    """Resets the shared Gemini CircuitBreaker (for test isolation)."""
    _shared_breaker.reset()


class RequestDeadline:
    """Shared wall-clock time budget across all Gemini calls in a single request."""

    def __init__(self, timeout_seconds: float, *, clock: Optional[Callable[[], float]] = None) -> None:
        self._clock = clock or time.monotonic
        self.timeout_seconds = max(0.01, float(timeout_seconds))
        self._started_at = self._clock()
        self._deadline = self._started_at + self.timeout_seconds
        self.exhausted = False

    def remaining_seconds(self) -> float:
        return max(0.0, self._deadline - self._clock())

    def is_expired(self) -> bool:
        if self.exhausted:
            return True
        if self._clock() >= self._deadline:
            self.exhausted = True
            return True
        return False

    def mark_exhausted(self) -> None:
        self.exhausted = True


_active_request_deadline: ContextVar[Optional[RequestDeadline]] = ContextVar(
    "evidenceflow_gemini_request_deadline",
    default=None,
)


def get_active_request_deadline() -> Optional[RequestDeadline]:
    """Returns the active per-request Gemini deadline, if one is set."""
    return _active_request_deadline.get()


@contextmanager
def request_gemini_deadline(
    settings: Optional[Any] = None,
    *,
    timeout_seconds: Optional[float] = None,
    clock: Optional[Callable[[], float]] = None,
) -> Iterator[Optional[RequestDeadline]]:
    """
    Binds a single shared Gemini deadline for the duration of one request.
    Automatically activates when DEMO_MODE=true unless timeout_seconds is passed explicitly.
    """
    eff_seconds: Optional[float] = timeout_seconds
    if eff_seconds is None and settings is not None and bool(getattr(settings, "DEMO_MODE", False)):
        eff_seconds = float(getattr(settings, "DEMO_REQUEST_GEMINI_DEADLINE_SECONDS", 20.0))

    if eff_seconds is None or eff_seconds <= 0.0:
        yield None
        return

    deadline = RequestDeadline(eff_seconds, clock=clock)
    token = _active_request_deadline.set(deadline)
    try:
        yield deadline
    finally:
        _active_request_deadline.reset(token)


def get_effective_llm_timeout(settings: Optional[Any]) -> float:
    """Returns DEMO_LLM_TIMEOUT_SECONDS in demo mode, else LLM_TIMEOUT_SECONDS."""
    if settings is not None and bool(getattr(settings, "DEMO_MODE", False)):
        return float(getattr(settings, "DEMO_LLM_TIMEOUT_SECONDS", 20.0))
    return float(getattr(settings, "LLM_TIMEOUT_SECONDS", 30.0))


def get_effective_llm_max_retries(settings: Optional[Any]) -> int:
    """Returns DEMO_LLM_MAX_RETRIES in demo mode, else LLM_MAX_RETRIES."""
    if settings is not None and bool(getattr(settings, "DEMO_MODE", False)):
        return int(getattr(settings, "DEMO_LLM_MAX_RETRIES", 1))
    return int(getattr(settings, "LLM_MAX_RETRIES", 2))


def create_gemini_client(api_key: str, timeout_seconds: float = 30.0) -> Any:
    """Creates a google.genai.Client configured with an HTTP request timeout in milliseconds."""
    from google import genai
    from google.genai import types

    timeout_ms = max(50, int(float(timeout_seconds) * 1000))
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )


def _is_retryable_exception(exc: BaseException) -> bool:
    """Determines whether an exception represents a transient failure safe to retry."""
    if isinstance(exc, (TimeoutError, FuturesTimeoutError, ConnectionError, httpx.TimeoutException, httpx.TransportError)):
        return True

    msg = str(exc).lower()
    transient_markers = (
        "429",
        "500",
        "502",
        "503",
        "504",
        "remoteprotocolerror",
        "timeout",
        "timed out",
        "rate limit",
        "resource_exhausted",
        "unavailable",
        "connection reset",
    )
    if any(marker in msg for marker in transient_markers):
        return True

    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(status_code, int) and (status_code == 429 or 500 <= status_code < 600):
        return True

    return False


def _is_quota_error(exc: BaseException) -> bool:
    """Returns True when an exception indicates a Gemini API rate-limit or quota exhaustion."""
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(status_code, int) and status_code == 429:
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in ("429", "resource_exhausted", "quota", "rate limit"))


def _call_with_timeout(fn: Callable[[], Any], timeout_seconds: float) -> Any:
    """Runs fn() with a hard non-blocking wall-clock deadline."""
    pool = ThreadPoolExecutor(max_workers=1)
    fut = pool.submit(fn)
    try:
        return fut.result(timeout=timeout_seconds)
    except FuturesTimeoutError as exc:
        fut.cancel()
        raise TimeoutError(f"Gemini API call timed out after {timeout_seconds:.2f}s") from exc
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def invoke_gemini_with_resilience(
    client: Any,
    model: str,
    contents: str,
    settings: Optional[Any] = None,
    breaker: Optional[CircuitBreaker] = None,
    timeout_seconds: Optional[float] = None,
    max_retries: Optional[int] = None,
    backoff_seconds: Optional[float] = None,
) -> LLMCallResult:
    """
    Executes client.models.generate_content(model=..., contents=...) with:
      1. Circuit breaker pre-check (immediate fallback when open)
      2. Per-attempt hard timeout
      3. Exponential backoff retries on transient failures (429/5xx/network/timeout)
      4. Accurate pure API latency and sleep tracking
    """
    eff_timeout = float(
        timeout_seconds
        if timeout_seconds is not None
        else get_effective_llm_timeout(settings)
    )
    eff_retries = int(
        max_retries
        if max_retries is not None
        else get_effective_llm_max_retries(settings)
    )
    eff_backoff = float(
        backoff_seconds
        if backoff_seconds is not None
        else getattr(settings, "LLM_RETRY_BACKOFF_SECONDS", 2.0)
    )
    cb_threshold = int(getattr(settings, "LLM_CIRCUIT_BREAKER_THRESHOLD", 3))
    cb_cooldown = float(getattr(settings, "LLM_CIRCUIT_BREAKER_COOLDOWN_SECONDS", 60.0))

    cb = breaker or get_gemini_circuit_breaker()
    if breaker is None:
        cb.configure(failure_threshold=cb_threshold, cooldown_seconds=cb_cooldown)

    deadline = get_active_request_deadline()
    if deadline is not None and deadline.is_expired():
        logger.warning("Gemini shared request deadline exceeded; skipping API call.")
        return LLMCallResult(
            ok=False,
            timed_out=True,
            attempts=0,
            retry_count=0,
            error="REQUEST_DEADLINE_EXCEEDED",
            circuit_state=cb.state,
        )

    if not cb.allow_request():
        logger.warning("Gemini circuit breaker is OPEN; skipping API call and routing to fallback.")
        return LLMCallResult(
            ok=False,
            circuit_open=True,
            attempts=0,
            retry_count=0,
            error="CIRCUIT_OPEN",
            circuit_state=cb.state,
        )

    max_attempts = 1 + max(0, eff_retries)
    attempts = 0
    pure_api_latency_ms = 0.0
    sleep_duration_ms = 0.0
    last_error: Optional[BaseException] = None
    timed_out = False

    for attempt in range(1, max_attempts + 1):
        if deadline is not None and deadline.is_expired():
            timed_out = True
            if last_error is None:
                last_error = TimeoutError("REQUEST_DEADLINE_EXCEEDED")
            break
        attempt_timeout = eff_timeout
        if deadline is not None:
            rem = deadline.remaining_seconds()
            if rem <= 0.0:
                deadline.mark_exhausted()
                timed_out = True
                if last_error is None:
                    last_error = TimeoutError("REQUEST_DEADLINE_EXCEEDED")
                break
            attempt_timeout = min(eff_timeout, rem)

        attempts += 1
        t_start = time.perf_counter()
        try:
            response = _call_with_timeout(
                lambda: client.models.generate_content(model=model, contents=contents),
                timeout_seconds=attempt_timeout,
            )
            pure_api_latency_ms += (time.perf_counter() - t_start) * 1000.0
            cb.record_success()
            return LLMCallResult(
                ok=True,
                response=response,
                attempts=attempts,
                retry_count=max(0, attempts - 1),
                pure_api_latency_ms=round(pure_api_latency_ms, 3),
                sleep_duration_ms=round(sleep_duration_ms, 3),
                circuit_state=cb.state,
            )
        except Exception as exc:
            pure_api_latency_ms += (time.perf_counter() - t_start) * 1000.0
            last_error = exc
            if isinstance(exc, (TimeoutError, FuturesTimeoutError, httpx.TimeoutException)):
                timed_out = True
            if deadline is not None and deadline.is_expired():
                timed_out = True
                break
            if attempt < max_attempts and _is_retryable_exception(exc):
                delay_s = eff_backoff * (2 ** (attempt - 1))
                if deadline is not None and deadline.remaining_seconds() <= delay_s + 0.05:
                    deadline.mark_exhausted()
                    timed_out = True
                    break
                if delay_s > 0:
                    t_sleep = time.perf_counter()
                    time.sleep(delay_s)
                    sleep_duration_ms += (time.perf_counter() - t_sleep) * 1000.0
                continue
            break

    prev_state = cb.state
    if last_error is not None and _is_quota_error(last_error):
        emit_alert(
            event="gemini_quota_exceeded",
            severity="warning",
            message="Gemini API quota or rate limit exceeded (429 RESOURCE_EXHAUSTED); routing to fallback.",
            details={"model": model, "attempts": attempts},
        )
    cb.record_failure()
    if prev_state != "open" and cb.state == "open":
        emit_alert(
            event="circuit_breaker_open",
            severity="error",
            message="Gemini circuit breaker opened after consecutive failures; using offline fallback.",
            details={"model": model, "failure_threshold": cb_threshold, "cooldown_seconds": cb_cooldown},
        )
    return LLMCallResult(
        ok=False,
        timed_out=timed_out,
        attempts=attempts,
        retry_count=max(0, attempts - 1),
        pure_api_latency_ms=round(pure_api_latency_ms, 3),
        sleep_duration_ms=round(sleep_duration_ms, 3),
        error=str(last_error) if last_error else "UNKNOWN_ERROR",
        circuit_state=cb.state,
    )
