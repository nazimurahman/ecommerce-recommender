"""
Timing utilities.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Generator

from recommender.logging_config import get_logger

logger = get_logger(__name__)


@contextmanager
def timed_block(name: str) -> Generator[None, None, None]:
    """Log the duration of a block of code."""
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info("timed_block", name=name, elapsed_ms=round(elapsed_ms, 2))