"""
Performance tracking: record per-request latency and throughput.

We store a rolling window of latencies in memory so we can compute
percentiles without querying Prometheus. In production, Prometheus is
the source of truth; this module is a lightweight local view.
"""

from __future__ import annotations

from collections import deque
from typing import Deque

import numpy as np


class PerformanceTracker:
    """Rolling-window latency tracker."""

    def __init__(self, window_size: int = 1000) -> None:
        # deque with maxlen automatically evicts old samples.
        self.latencies: Deque[float] = deque(maxlen=window_size)

    def record(self, latency_seconds: float) -> None:
        self.latencies.append(latency_seconds)

    def p95_ms(self) -> float:
        if not self.latencies:
            return 0.0
        return float(np.percentile(list(self.latencies), 95) * 1000)

    def throughput_per_second(self, window_seconds: float) -> float:
        if window_seconds <= 0:
            return 0.0
        return len(self.latencies) / window_seconds