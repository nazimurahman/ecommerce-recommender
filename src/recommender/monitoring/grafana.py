"""
Grafana dashboard provisioning.

Generates a dashboard JSON that can be imported into Grafana. The
dashboard has panels for: request rate, error rate, p95 latency, and
recommendation volume.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def build_dashboard() -> Dict[str, Any]:
    """Return a Grafana dashboard definition as a dict."""
    return {
        "dashboard": {
            "title": "Recommender Service",
            "tags": ["recommender", "ml"],
            "timezone": "browser",
            "panels": [
                {
                    "title": "Request Rate",
                    "type": "graph",
                    "targets": [
                        {"expr": "rate(recommendation_requests_total[5m])"}
                    ],
                },
                {
                    "title": "Error Rate",
                    "type": "graph",
                    "targets": [
                        {"expr": "rate(recommendation_errors_total[5m])"}
                    ],
                },
                {
                    "title": "P95 Latency",
                    "type": "graph",
                    "targets": [
                        {
                            "expr": "histogram_quantile(0.95, rate(recommendation_latency_seconds_bucket[5m]))"
                        }
                    ],
                },
                {
                    "title": "Recommendations Generated",
                    "type": "graph",
                    "targets": [
                        {"expr": "rate(recommendations_generated_total[5m])"}
                    ],
                },
            ],
        }
    }


def write_dashboard(path: Path) -> Path:
    """Persist the dashboard JSON to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_dashboard(), indent=2))
    return path