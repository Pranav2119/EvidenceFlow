"""
rate_limiter.py: Redis-backed per-user sliding-window rate limiter for FastAPI.
Uses an atomic Redis Sorted Set Lua script so multi-worker deployments enforce exact limits.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import logging
import os
import threading
import time
from typing import Any, Callable, Deque, Dict, Optional
import uuid

from evidenceflow.cache.redis_stores import create_redis_client
from evidenceflow.config import get_settings

logger = logging.getLogger(__name__)


class RateLimiterUnavailableError(RuntimeError):
    """Raised in production when Redis is unreachable and rate limiting fails closed."""

_SLIDING_WINDOW_LUA = """
local key = KEYS[1]
local now_ms = tonumber(ARGV[1])
local window_ms = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local member = ARGV[4]

local cutoff = now_ms - window_ms
redis.call('ZREMRANGEBYSCORE', key, '-inf', cutoff)
local count = redis.call('ZCARD', key)

if count >= limit then
    local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
    local reset_ms = window_ms
    if oldest and #oldest >= 2 then
        reset_ms = math.max(1000, window_ms - (now_ms - tonumber(oldest[2])))
    end
    redis.call('PEXPIRE', key, window_ms)
    return {0, 0, math.ceil(reset_ms / 1000)}
end

redis.call('ZADD', key, now_ms, member)
redis.call('PEXPIRE', key, window_ms)
local remaining = math.max(0, limit - (count + 1))
return {1, remaining, math.ceil(window_ms / 1000)}
"""


@dataclass
class RateLimitResult:
    """Outcome of a single per-user rate limit check."""

    allowed: bool
    limit: int
    remaining: int
    reset_after_seconds: int


class RedisRateLimiter:
    """
    Per-user sliding-window rate limiter backed by Redis (with optional in-memory fallback
    only when Redis is disabled/unavailable in non-production testing).
    """

    def __init__(
        self,
        redis_client: Optional[Any] = None,
        *,
        limit: Optional[int] = None,
        window_seconds: Optional[int] = None,
        prefix: str = "evidenceflow:ratelimit",
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        settings = get_settings()
        self.limit = int(limit if limit is not None else getattr(settings, "API_RATE_LIMIT_REQUESTS", 60))
        self.window_seconds = int(
            window_seconds if window_seconds is not None else getattr(settings, "API_RATE_LIMIT_WINDOW_SECONDS", 60)
        )
        self.prefix = prefix
        self._clock = clock

        if redis_client is not None:
            self._redis = redis_client
        elif getattr(settings, "REDIS_ENABLED", True):
            sec_url = getattr(settings, "REDIS_SECURITY_URL", None) or getattr(settings, "REDIS_URL", None)
            self._redis = create_redis_client(sec_url, require_redis=False)
        else:
            self._redis = None

        self._lua = self._redis.register_script(_SLIDING_WINDOW_LUA) if self._redis is not None else None
        self._mem_lock = threading.RLock()
        self._mem_windows: Dict[str, Deque[float]] = defaultdict(deque)

    def _now(self) -> float:
        return self._clock() if self._clock is not None else time.time()

    @property
    def backend(self) -> str:
        return "redis" if self._redis is not None else "memory"

    def check(self, subject_key: str) -> RateLimitResult:
        """
        Records and checks whether subject_key (hashed API key) is within the allowed quota.
        When Redis fails mid-request:
          - In production: fails closed (raises RateLimiterUnavailableError -> HTTP 503).
          - In development/test: logs warning and degrades to in-memory sliding window.
        """
        clean_key = (subject_key or "anonymous").strip()
        if self._lua is not None:
            now_ms = int(self._now() * 1000)
            window_ms = max(1000, self.window_seconds * 1000)
            member = f"{now_ms}:{uuid.uuid4().hex[:8]}"
            try:
                res = self._lua(
                    keys=[f"{self.prefix}:{clean_key}"],
                    args=[now_ms, window_ms, self.limit, member],
                )
                allowed = bool(int(res[0]))
                remaining = int(res[1])
                reset_s = max(1, int(res[2]))
                return RateLimitResult(
                    allowed=allowed,
                    limit=self.limit,
                    remaining=remaining,
                    reset_after_seconds=reset_s,
                )
            except Exception as exc:
                settings = get_settings()
                env = (os.getenv("APP_ENV") or getattr(settings, "APP_ENV", "development") or "").strip().lower()
                if env in {"production", "prod"}:
                    raise RateLimiterUnavailableError("Rate limiting backend unavailable") from exc
                logger.warning("Redis rate limiter error (%s); degrading to in-memory window.", exc)

        now_s = self._now()
        cutoff = now_s - self.window_seconds
        with self._mem_lock:
            dq = self._mem_windows[clean_key]
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.limit:
                reset_s = max(1, int(self.window_seconds - (now_s - dq[0])) + 1)
                return RateLimitResult(
                    allowed=False,
                    limit=self.limit,
                    remaining=0,
                    reset_after_seconds=reset_s,
                )
            dq.append(now_s)
            remaining = max(0, self.limit - len(dq))
            return RateLimitResult(
                allowed=True,
                limit=self.limit,
                remaining=remaining,
                reset_after_seconds=self.window_seconds,
            )
