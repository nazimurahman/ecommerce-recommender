"""
Online learning: incremental updates to a model as new events arrive.

In production, we do not retrain from scratch every hour. Instead we
update model parameters incrementally. This module implements a simple
online popularity model that updates its counts per event, and a
sketch-based approximate collaborative model using count-min sketches
(conceptually; here we use a dict for clarity).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import pandas as pd

from recommender.constants import EVENT_WEIGHTS
from recommender.models.base import BaseRecommender


class OnlinePopularityRecommender(BaseRecommender):
    """Popularity model that updates incrementally."""

    def __init__(self) -> None:
        self.scores: Dict[str, float] = defaultdict(float)

    def fit(self, interactions: pd.DataFrame, **kwargs) -> "OnlinePopularityRecommender":
        """Bulk fit: iterate interactions once and accumulate scores."""
        for _, row in interactions.iterrows():
            self.update(row["product_id"], row["event_type"])
        return self

    def update(self, product_id: str, event_type: str) -> None:
        """Update score for one event. Safe to call per-event in a stream."""
        weight = EVENT_WEIGHTS.get(event_type, 1.0)
        self.scores[product_id] += weight

    def predict(self, user_id: str, top_k: int = 10, **kwargs) -> List[str]:
        """Return top-k by current score."""
        ranked = sorted(self.scores.items(), key=lambda kv: kv[1], reverse=True)
        return [item for item, _ in ranked[:top_k]]