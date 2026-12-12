"""
conftest.py: Shared pytest isolation fixtures.
Isolates Redis cache keys per test via unique REDIS_CACHE_PREFIX and cleans them up
on teardown, while keeping intra-test cross-instance persistence active.
"""

import uuid
import pytest

from evidenceflow.config import get_settings


@pytest.fixture(autouse=True)
def _isolate_redis_cache_prefix(monkeypatch):
    settings = get_settings()
    test_prefix = f"evidenceflow:test:{uuid.uuid4().hex[:12]}"
    monkeypatch.setattr(settings, "REDIS_CACHE_PREFIX", test_prefix)
    yield
    if getattr(settings, "REDIS_ENABLED", True):
        try:
            from evidenceflow.cache.redis_stores import create_redis_client

            client = create_redis_client(settings.REDIS_URL, require_redis=False)
            if client is not None:
                keys = list(client.scan_iter(match=f"{test_prefix}:*"))
                if keys:
                    client.delete(*keys)
        except Exception:
            pass
