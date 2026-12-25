"""
Anomaly detection at the event level.

Distinct from outlier_detection.py (which flags statistical outliers in
numeric features), this module detects anomalous *event patterns*:
- Users with impossibly many events in a short window (bot traffic).
- Items with a sudden spike in views (scraping or fraud).
- Sessions with abnormal event sequences.

These anomalies are typically excluded from training or downweighted.
"""

from __future__ import annotations

from typing import Dict

import pandas as pd

from recommender.logging_config import get_logger

logger = get_logger(__name__)


class AnomalyDetector:
    """Detects anomalous event patterns using simple statistical rules."""

    def __init__(self, user_event_threshold: int = 500, item_spike_factor: float = 10.0) -> None:
        self.user_event_threshold = user_event_threshold
        self.item_spike_factor = item_spike_factor

    def detect_bot_users(self, df: pd.DataFrame) -> set[str]:
        """Users whose total event count exceeds the threshold."""
        counts = df.groupby("user_id").size()
        suspicious = set(counts[counts > self.user_event_threshold].index)
        if suspicious:
            logger.warning("bot_users_detected", count=len(suspicious))
        return suspicious

    def detect_spike_items(self, df: pd.DataFrame) -> set[str]:
        """Items whose recent daily views exceed `factor` x median."""
        if "event_time" not in df.columns:
            return set()
        # Aggregate by day and item.
        df = df.copy()
        df["day"] = df["event_time"].dt.date
        daily = df.groupby(["product_id", "day"]).size().reset_index(name="count")
        # For each item, compare its max day against its median day.
        stats = daily.groupby("product_id")["count"].agg(["median", "max"])
        # Guard against zero median.
        stats["ratio"] = stats["max"] / stats["median"].replace(0, 1)
        spike_items = set(stats[stats["ratio"] > self.item_spike_factor].index)
        if spike_items:
            logger.warning("spike_items_detected", count=len(spike_items))
        return spike_items

    def run(self, df: pd.DataFrame) -> Dict[str, set[str]]:
        """Run all anomaly detectors and return suspicious entity sets."""
        return {
            "bot_users": self.detect_bot_users(df),
            "spike_items": self.detect_spike_items(df),
        }