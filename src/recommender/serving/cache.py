"""
Caching layer.

We use Redis when available, falling back to an in-memory dict for local
development. Cache keys incorporate the user, k, and filters so that
different requests do not collide.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Optional

from recommender.logging_config import get_logger

logger = get_logger(__name__)


class MemoryCache:
    """Simple in-memory TTL cache."""

    def __init__(self) -> None:
        # key -> (value, expiry_timestamp)
        self._store: dict[str, tuple[Any, float]] = {}

    def get(self, key: str) -> Optional[Any]:
        entry = self._store.get(key)
        if entry is None:
            return None
        value, expiry = entry
        if time.time() > expiry:
            # Lazy eviction on read.
            self._store.pop(key, None)
            return None
        return value

    def set(self, key: str, value: Any, ttl: int = 300) -> None:
        self._store[key] = (value, time.time() + ttl)


class RedisCache:
    """Redis-backed cache. Falls back to MemoryCache if Redis is down."""

    def __init__(self, url: str) -> None:
        self.url = url
        self._client = None
        self._fallback = MemoryCache()
        try:
            import redis

            self._client = redis.from_url(url, decode_responses=True)
            self._client.ping()
            logger.info("redis_connected", url=url)
        except Exception as exc:  # noqa: BLE001
            logger.warning("redis_unavailable", error=str(exc))
            self._client = None

    def get(self, key: str) -> Optional[Any]:
        if self._client is None:
            return self._fallback.get(key)
        try:
            raw = self._client.get(key)
            return json.loads(raw) if raw else None
        except Exception:
            return self._fallback.get(key)

    def set(self, key: str, value: Any, ttl: int = 300) -> None:
        if self._client is None:
            self._fallback.set(key, value, ttl)
            return
        try:
            self._client.setex(key, ttl, json.dumps(value, default=str))
        except Exception:
            self._fallback.set(key, value, ttl)


def get_cache():
    """Factory that returns Redis cache if configured, else memory."""
    url = os.environ.get("REDIS_URL")
    if url:
        return RedisCache(url)
    return MemoryCache()