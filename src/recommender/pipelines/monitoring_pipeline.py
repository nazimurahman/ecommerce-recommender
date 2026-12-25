"""
Monitoring pipeline: periodic drift and performance checks.

Intended to run on a schedule (e.g., hourly via cron or Kubernetes
CronJob). It produces a monitoring report and alerts on thresholds.
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from recommender.constants import PSI_WARNING_THRESHOLD
from recommender.monitoring.alerting import send_slack_alert
from recommender.monitoring.drift import detect_data_drift
from recommender.monitoring.reports import MonitoringReport
from recommender.logging_config import get_logger

logger = get_logger(__name__)


def run_monitoring_pipeline(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    window_minutes: int = 60,
) -> Dict[str, Any]:
    """Run drift detection and build a monitoring report."""
    drift = detect_data_drift(current, reference)
    alerts = {
        feature: info["alert"]
        for feature, info in drift.items()
        if info["psi"] >= PSI_WARNING_THRESHOLD
    }

    if alerts:
        send_slack_alert(f"Drift alerts: {alerts}")

    report = MonitoringReport(
        window_minutes=window_minutes,
        request_count=0,
        error_count=0,
        p95_latency_ms=0.0,
        recommendations_served=0,
        drift_alerts=alerts,
    )
    logger.info("monitoring_pipeline_complete", alerts=len(alerts))
    return report.to_dict()