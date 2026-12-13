"""
conftest.py: Shared pytest isolation fixtures.
Isolates Redis cache keys per test via unique REDIS_CACHE_PREFIX and cleans up
only keys created under the session test namespace at session end.
"""

import uuid
import pytest

from evidenceflow.config import get_settings
from evidenceflow.llm_resilience import reset_gemini_circuit_breaker

_SESSION_PREFIX = f"evidenceflow:test:{uuid.uuid4().hex[:8]}"


@pytest.fixture(autouse=True)
def _isolate_test_state(request, monkeypatch):
    reset_gemini_circuit_breaker()
    settings = get_settings()
    test_prefix = f"{_SESSION_PREFIX}:{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(settings, "REDIS_CACHE_PREFIX", test_prefix)

    # Default every test to offline mode unless explicitly marked `@pytest.mark.live`.
    if request.node.get_closest_marker("live") is None:
        monkeypatch.setenv("GEMINI_API_KEY", "")
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.setattr(settings, "GEMINI_API_KEY", "")

    yield
    reset_gemini_circuit_breaker()


@pytest.fixture(scope="session", autouse=True)
def _cleanup_session_redis_keys():
    yield
    settings = get_settings()
    if getattr(settings, "REDIS_ENABLED", True):
        try:
            from evidenceflow.cache.redis_stores import create_redis_client

            client = create_redis_client(settings.REDIS_URL, require_redis=False)
            if client is not None:
                keys = list(client.scan_iter(match=f"{_SESSION_PREFIX}:*"))
                if keys:
                    client.delete(*keys)
        except Exception:
            pass
