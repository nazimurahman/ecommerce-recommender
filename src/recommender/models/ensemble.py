"""
Ensemble methods: combine multiple recommenders into one ranking.

Two common strategies:
- Score averaging: each model produces scores, we average them.
- Rank averaging: each model produces a ranked list, we average ranks.

Rank averaging is robust to score scale differences and is the default
for heterogeneous ensembles.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import pandas as pd

from recommender.models.base import BaseRecommender


class RankEnsemble(BaseRecommender):
    """Ensemble that averages reciprocal ranks across base models."""

    def __init__(self, models: List[BaseRecommender], weights: List[float] | None = None) -> None:
        self.models = models
        self.weights = weights or [1.0] * len(models)

    def fit(self, interactions: pd.DataFrame, **kwargs) -> "RankEnsemble":
        """Fit each base model."""
        for model in self.models:
            model.fit(interactions, **kwargs)
        return self

    def predict(self, user_id: str, top_k: int = 10, **kwargs) -> List[str]:
        """Combine base predictions with reciprocal rank fusion."""
        # Reciprocal rank fusion: score = sum(weight / (rank + 60)).
        # The 60 constant is the standard RRF smoothing factor.
        scores: Dict[str, float] = defaultdict(float)
        for model, weight in zip(self.models, self.weights):
            recs = model.predict(user_id, top_k=top_k * 3, **kwargs)
            for rank, item in enumerate(recs):
                scores[item] += weight / (rank + 60)
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return [item for item, _ in ranked[:top_k]]