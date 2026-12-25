"""
Prometheus integration helpers.

Provides a context manager for timing blocks of code and recording them
into Prometheus histograms.
"""

from __future__ import annotations

import time
from contextlib import contextmanager

from recommender.monitoring.metrics import LATENCY


@contextmanager
def timed(endpoint: str):
    """Context manager that observes elapsed time in the LATENCY histogram."""
    start = time.time()
    try:
        yield
    finally:
        LATENCY.labels(endpoint=endpoint).observe(time.time() - start)