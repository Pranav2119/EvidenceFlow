"""
redis_stores.py: Redis-backed data store adapters for ScopedCacheManager.
Implements dict/LRU/list interfaces over Redis hashes, sorted sets, and lists
so key_generator, admission, and validator work unchanged with durable Redis state.
"""

from __future__ import annotations

from collections.abc import MutableMapping
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Type, TypeVar

from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_POOL_LOCK = threading.RLock()
_REDIS_POOLS: Dict[Tuple[str, Optional[str]], Any] = {}


def _get_redis_pool(url: str, password: Optional[str]) -> Any:
    import redis

    key = (url, password)
    with _POOL_LOCK:
        pool = _REDIS_POOLS.get(key)
        if pool is None:
            pool_kwargs: Dict[str, Any] = {
                "decode_responses": True,
                "socket_connect_timeout": 2.0,
                "socket_timeout": 2.0,
                "max_connections": 32,
            }
            if password:
                pool_kwargs["password"] = password
            pool = redis.ConnectionPool.from_url(url, **pool_kwargs)
            _REDIS_POOLS[key] = pool
        return pool


def create_redis_client(
    redis_url: Optional[str] = None,
    *,
    require_redis: bool = False,
    password: Optional[str] = None,
) -> Optional[Any]:
    """
    Creates and pings a pooled Redis client.
    In production (or when require_redis=True), raises if Redis is unreachable.
    In development/test with require_redis=False, logs a warning and returns None.
    """
    import redis

    from evidenceflow.config import get_settings

    settings = get_settings()
    url = redis_url or getattr(settings, "REDIS_URL", "redis://localhost:6379/0")
    if password is None:
        sec_url = getattr(settings, "REDIS_SECURITY_URL", None)
        if sec_url and url == sec_url:
            password = (getattr(settings, "REDIS_SECURITY_PASSWORD", "") or "").strip() or None
        else:
            password = (getattr(settings, "REDIS_PASSWORD", "") or "").strip() or None
    else:
        password = password.strip() or None
    env = (os.getenv("APP_ENV") or getattr(settings, "APP_ENV", "development") or "").strip().lower()
    must_connect = require_redis or env in {"production", "prod"}

    try:
        from urllib.parse import urlparse

        parsed = urlparse(url)
        eff_pwd = None if parsed.password else password
        pool = _get_redis_pool(url, eff_pwd)
        client = redis.Redis(connection_pool=pool)
        client.ping()
        return client
    except Exception as exc:
        if must_connect:
            raise RuntimeError(f"Redis connection failed for '{url}': {exc}") from exc
        logger.warning("Redis unavailable at '%s' (%s); falling back to in-memory cache.", url, exc)
        return None


class RedisLRUStore(MutableMapping):
    """
    Bounded LRU store backed by a Redis Hash (data) and Sorted Set (LRU timestamps).
    Drop-in replacement for LRUCache supporting dict membership, len, del, items, and get_and_touch.
    """

    def __init__(
        self,
        client: Any,
        prefix: str,
        layer: str,
        model_cls: Type[T],
        maxsize: int = 2000,
    ) -> None:
        self._client = client
        self._data_key = f"{prefix}:{layer}:data"
        self._lru_key = f"{prefix}:{layer}:lru"
        self._model_cls = model_cls
        self.maxsize = max(1, int(maxsize))

    def _deserialize(self, raw: str) -> T:
        return self._model_cls.model_validate_json(raw)

    def get_and_touch(self, key: str) -> Optional[T]:
        raw = self._client.hget(self._data_key, key)
        if raw is None:
            return None
        self._client.zadd(self._lru_key, {key: float(time.time_ns())})
        return self._deserialize(raw)

    def put(self, key: str, value: T) -> None:
        raw = value.model_dump_json()
        pipe = self._client.pipeline()
        pipe.hset(self._data_key, key, raw)
        pipe.zadd(self._lru_key, {key: float(time.time_ns())})
        pipe.execute()

        current_len = int(self._client.hlen(self._data_key))
        overflow = current_len - self.maxsize
        if overflow > 0:
            evicted = self._client.zpopmin(self._lru_key, overflow)
            evict_keys = [item[0] for item in evicted if item and item[0] is not None]
            if evict_keys:
                self._client.hdel(self._data_key, *evict_keys)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return bool(self._client.hexists(self._data_key, key))

    def __getitem__(self, key: str) -> T:
        raw = self._client.hget(self._data_key, key)
        if raw is None:
            raise KeyError(key)
        return self._deserialize(raw)

    def __setitem__(self, key: str, value: T) -> None:
        self.put(key, value)

    def __delitem__(self, key: str) -> None:
        removed = int(self._client.hdel(self._data_key, key))
        self._client.zrem(self._lru_key, key)
        if not removed:
            raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._client.hkeys(self._data_key))

    def __len__(self) -> int:
        return int(self._client.hlen(self._data_key))

    def items(self) -> List[Tuple[str, T]]:  # type: ignore[override]
        raw_map = self._client.hgetall(self._data_key)
        return [(k, self._deserialize(v)) for k, v in raw_map.items()]

    def clear(self) -> None:
        self._client.delete(self._data_key, self._lru_key)


class RedisSemanticList:
    """
    FIFO-bounded list of SemanticCacheEntry backed by a Redis Hash + Redis List.
    """

    def __init__(
        self,
        client: Any,
        prefix: str,
        model_cls: Type[T],
        maxsize: int = 1000,
    ) -> None:
        self._client = client
        self._data_key = f"{prefix}:l2_semantic:data"
        self._order_key = f"{prefix}:l2_semantic:order"
        self._model_cls = model_cls
        self.maxsize = max(1, int(maxsize))

    def append(self, entry: T) -> None:
        entry_id = getattr(entry, "id")
        pipe = self._client.pipeline()
        pipe.hset(self._data_key, entry_id, entry.model_dump_json())
        pipe.rpush(self._order_key, entry_id)
        pipe.execute()

        current_len = int(self._client.llen(self._order_key))
        while current_len > self.maxsize:
            oldest_id = self._client.lpop(self._order_key)
            if oldest_id is None:
                break
            self._client.hdel(self._data_key, oldest_id)
            current_len -= 1

    def update(self, entry: T) -> None:
        entry_id = getattr(entry, "id")
        self._client.hset(self._data_key, entry_id, entry.model_dump_json())

    def remove_matching(self, predicate: Callable[[T], bool]) -> int:
        """Removes all entries for which predicate(entry) is True; returns eviction count."""
        entries = list(self)
        drop_ids = [getattr(e, "id") for e in entries if predicate(e)]
        if not drop_ids:
            return 0
        drop_set = set(drop_ids)
        kept_ids = [getattr(e, "id") for e in entries if getattr(e, "id") not in drop_set]
        pipe = self._client.pipeline()
        pipe.hdel(self._data_key, *drop_ids)
        pipe.delete(self._order_key)
        if kept_ids:
            pipe.rpush(self._order_key, *kept_ids)
        pipe.execute()
        return len(drop_ids)

    def __iter__(self) -> Iterator[T]:
        ids = self._client.lrange(self._order_key, 0, -1)
        if not ids:
            return iter(())
        raws = self._client.hmget(self._data_key, ids)
        out: List[T] = []
        for raw in raws:
            if raw is not None:
                out.append(self._model_cls.model_validate_json(raw))
        return iter(out)

    def __len__(self) -> int:
        return int(self._client.llen(self._order_key))

    def clear(self) -> None:
        self._client.delete(self._data_key, self._order_key)


class RedisHashDict(MutableMapping):
    """Redis Hash-backed MutableMapping for L5 verified-claim cache."""

    def __init__(self, client: Any, prefix: str, layer: str, model_cls: Type[T]) -> None:
        self._client = client
        self._data_key = f"{prefix}:{layer}:data"
        self._model_cls = model_cls

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return bool(self._client.hexists(self._data_key, key))

    def __getitem__(self, key: str) -> T:
        raw = self._client.hget(self._data_key, key)
        if raw is None:
            raise KeyError(key)
        return self._model_cls.model_validate_json(raw)

    def __setitem__(self, key: str, value: T) -> None:
        self._client.hset(self._data_key, key, value.model_dump_json())

    def __delitem__(self, key: str) -> None:
        removed = int(self._client.hdel(self._data_key, key))
        if not removed:
            raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._client.hkeys(self._data_key))

    def __len__(self) -> int:
        return int(self._client.hlen(self._data_key))

    def items(self) -> List[Tuple[str, T]]:  # type: ignore[override]
        raw_map = self._client.hgetall(self._data_key)
        return [(k, self._model_cls.model_validate_json(v)) for k, v in raw_map.items()]

    def clear(self) -> None:
        self._client.delete(self._data_key)
