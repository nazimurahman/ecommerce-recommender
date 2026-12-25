"""
Rate limiting middleware.

Implements a token bucket per client IP. The bucket has `capacity`
tokens and refills at `refill_rate` tokens per second. This is a
lightweight alternative to API gateway rate limiting and works well
for internal services.
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Dict, Tuple

from fastapi import HTTPException, Request
from starlette.middleware.base import BaseHTTPMiddleware


class TokenBucket:
    """Token bucket rate limiter."""

    def __init__(self, capacity: int, refill_rate: float) -> None:
        self.capacity = capacity
        self.refill_rate = refill_rate
        # tokens, last_refill_timestamp
        self.state: Dict[str, Tuple[float, float]] = defaultdict(lambda: (capacity, time.time()))

    def allow(self, key: str) -> bool:
        """Consume one token if available."""
        tokens, last = self.state[key]
        now = time.time()
        # Refill proportional to elapsed time, capped at capacity.
        tokens = min(self.capacity, tokens + (now - last) * self.refill_rate)
        if tokens < 1:
            self.state[key] = (tokens, now)
            return False
        self.state[key] = (tokens - 1, now)
        return True


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Apply rate limiting per client IP."""

    def __init__(self, app, capacity: int = 100, refill_rate: float = 10.0) -> None:
        super().__init__(app)
        self.bucket = TokenBucket(capacity, refill_rate)

    async def dispatch(self, request: Request, call_next):
        # Use X-Forwarded-For if behind a proxy, else client host.
        client = request.headers.get("x-forwarded-for") or request.client.host
        if not self.bucket.allow(client):
            raise HTTPException(status_code=429, detail="Rate limit exceeded")
        return await call_next(request)