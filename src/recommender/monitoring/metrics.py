"""
Prometheus metrics.

Every metric is registered at import time; the Prometheus client library
handles the registry. Counters are monotonic; histograms observe
distributions; gauges hold instantaneous values.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter(
    "recommendation_requests_total",
    "Total recommendation API requests",
    ["endpoint"],
)

ERRORS = Counter(
    "recommendation_errors_total",
    "Total recommendation API errors",
    ["endpoint", "error_type"],
)

# Buckets chosen to cover sub-100ms to 5s latencies.
LATENCY = Histogram(
    "recommendation_latency_seconds",
    "Recommendation request latency in seconds",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

RECOMMENDATIONS = Counter(
    "recommendations_generated_total",
    "Total recommendations generated",
)

MODEL_VERSION = Gauge(
    "recommender_model_version_info",
    "Active model version",
    ["version"],
)