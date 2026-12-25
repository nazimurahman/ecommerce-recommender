"""
Retraining pipeline: triggered when drift exceeds threshold.

Steps:
1. Detect drift between reference and current data.
2. If drift exceeds threshold, run training pipeline.
3. Register new model and notify.
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from recommender.constants import PSI_RETRAIN_THRESHOLD
from recommender.monitoring.alerting import send_slack_alert
from recommender.monitoring.drift import detect_data_drift
from recommender.pipelines.training_pipeline import run_training_pipeline
from recommender.logging_config import get_logger

logger = get_logger(__name__)


def run_retraining_pipeline(
    reference: pd.DataFrame, current: pd.DataFrame
) -> Dict[str, Any]:
    """Detect drift and retrain if needed."""
    drift = detect_data_drift(current, reference)
    # Find features with PSI above the retrain threshold.
    retrain_needed = any(
        v["psi"] >= PSI_RETRAIN_THRESHOLD for v in drift.values()
    )

    result: Dict[str, Any] = {"drift": drift, "retrained": False}
    if retrain_needed:
        logger.info("retrain_triggered")
        send_slack_alert("Recommender retraining triggered due to drift")
        result["training"] = run_training_pipeline()
        result["retrained"] = True
    return result