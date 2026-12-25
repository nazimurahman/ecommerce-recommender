"""
Popularity baseline.

Even in a deep-learning world, popularity remains the strongest
non-personalized baseline and the standard fallback for cold-start
users. If a personalized model cannot beat popularity, it is not ready
for production.
"""

from __future__ import annotations

from typing import List

import pandas as pd

from recommender.constants import EVENT_WEIGHTS
from recommender.models.base import BaseRecommender


class PopularityRecommender(BaseRecommender):
    """Ranks items by weighted interaction volume."""

    def __init__(self) -> None:
        # Series indexed by product_id with weighted popularity score.
        self.scores: pd.Series | None = None

    def fit(self, interactions: pd.DataFrame, **kwargs) -> "PopularityRecommender":
        """Compute weighted popularity per item."""
        # Map event types to weights; unknown events default to 1.
        weights = interactions["event_type"].map(EVENT_WEIGHTS).fillna(1.0)
        self.scores = (
            interactions.assign(weight=weights)
            .groupby("product_id")["weight"]
            .sum()
            .sort_values(ascending=False)
        )
        return self

    def predict(self, user_id: str, top_k: int = 10, **kwargs) -> List[str]:
        """Return top-k most popular items."""
        if self.scores is None:
            return []
        return self.scores.head(top_k).index.tolist()