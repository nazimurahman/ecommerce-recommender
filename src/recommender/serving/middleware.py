"""
HTTP middleware: request IDs and structured access logs.

Request IDs are essential for distributed tracing: every log line in a
request's lifecycle carries the same ID, making it easy to correlate.
"""

from __future__ import annotations

import time
import uuid

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

from recommender.logging_config import get_logger

logger = get_logger(__name__)


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach a request ID and emit an access log for every request."""

    async def dispatch(self, request: Request, call_next):
        # Prefer an incoming X-Request-ID so distributed traces line up.
        request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        request.state.request_id = request_id
        start = time.time()
        response = await call_next(request)
        elapsed_ms = (time.time() - start) * 1000
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "http_request",
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            latency_ms=round(elapsed_ms, 2),
        )
        return response