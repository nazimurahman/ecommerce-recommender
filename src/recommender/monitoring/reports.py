"""
Monitoring reports: summarize model health for dashboards and emails.

A report aggregates: request volume, error rate, latency percentiles,
recommendation count, and drift scores.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict


@dataclass
class MonitoringReport:
    """Structured monitoring snapshot."""

    window_minutes: int
    request_count: int
    error_count: int
    p95_latency_ms: float
    recommendations_served: int
    drift_alerts: Dict[str, str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "window_minutes": self.window_minutes,
            "request_count": self.request_count,
            "error_count": self.error_count,
            "error_rate": round(
                self.error_count / max(self.request_count, 1), 4
            ),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "recommendations_served": self.recommendations_served,
            "drift_alerts": self.drift_alerts,
        }