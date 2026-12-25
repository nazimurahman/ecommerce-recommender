"""
Reusable decorators.

- retry: retry a function with exponential backoff.
- memoize: cache function results in a dict.
"""

from __future__ import annotations

import time
from functools import wraps
from typing import Callable


def retry(max_attempts: int = 3, backoff_seconds: float = 1.0):
    """Retry decorator with exponential backoff."""

    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except Exception as exc:  # noqa: BLE001
                    last_exception = exc
                    # Sleep before retrying, except after the last attempt.
                    if attempt < max_attempts - 1:
                        time.sleep(backoff_seconds * (2 ** attempt))
            raise last_exception  # type: ignore[misc]

        return wrapper

    return decorator