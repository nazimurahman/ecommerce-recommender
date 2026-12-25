"""
Webhook handlers.

Webhooks let downstream systems react to recommender events: for example,
a CRM can be notified when a user's recommendations change, or a
monitoring system can be alerted when drift is detected.

Webhooks are delivered asynchronously via an internal queue. Here we
provide a registry and a synchronous dispatcher suitable for tests.
"""

from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable, Dict, List

import httpx

from recommender.logging_config import get_logger

logger = get_logger(__name__)


class WebhookRegistry:
    """Registry of webhook URLs by event type."""

    def __init__(self) -> None:
        self._hooks: Dict[str, List[str]] = {}

    def register(self, event_type: str, url: str) -> None:
        self._hooks.setdefault(event_type, []).append(url)

    async def dispatch(self, event_type: str, payload: Dict[str, Any]) -> None:
        """Send payload to all registered URLs for an event type."""
        urls = self._hooks.get(event_type, [])
        if not urls:
            return
        async with httpx.AsyncClient(timeout=5.0) as client:
            tasks = [self._deliver(client, url, payload) for url in urls]
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _deliver(self, client: httpx.AsyncClient, url: str, payload: Dict[str, Any]) -> None:
        try:
            await client.post(url, json=payload)
        except Exception as exc:  # noqa: BLE001
            logger.warning("webhook_failed", url=url, error=str(exc))