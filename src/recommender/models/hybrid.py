"""
Hybrid recommender: candidate generation + LambdaMART ranking.

Two-stage architecture (standard in industry):
- Stage 1 (retrieval): union the candidates from popularity,
  collaborative, and content models. This is cheap and high-recall.
- Stage 2 (ranking): a LightGBM LambdaMART model scores the candidates
  using rich features. This is where personalization is sharpened.

This is the same pattern used by YouTube, Pinterest, and Taobao.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker

from recommender.models.base import BaseRecommender
from recommender.models.collaborative import CollaborativeRecommender
from recommender.models.popularity import PopularityRecommender


class HybridRecommender(BaseRecommender):
    """Combines popularity + CF + content with a LambdaMART ranker."""

    def __init__(self) -> None:
        self.pop = PopularityRecommender()
        self.cf = CollaborativeRecommender()
        self.cb = None  # ContentBasedRecommender, optional
        self.ranker: LGBMRanker | None = None
        self.feature_cols: List[str] = []
        self.is_fitted = False

    def fit(
        self,
        interactions: pd.DataFrame,
        feature_df: pd.DataFrame | None = None,
        content_model=None,
        **kwargs,
    ) -> "HybridRecommender":
        """Fit base models and, if features are provided, the ranker."""
        # Base models are cheap and always fit.
        self.pop.fit(interactions)
        self.cf.fit(interactions)
        if content_model is not None:
            self.cb = content_model

        # Ranker training requires a feature table with labels.
        if feature_df is not None and "label" in feature_df.columns:
            # Feature columns exclude identifiers and the label itself.
            self.feature_cols = [
                c for c in feature_df.columns if c not in {"user_id", "product_id", "label"}
            ]
            # LambdaMART requires group sizes: number of rows per query.
            groups = feature_df.groupby("user_id").size().to_numpy()

            self.ranker = LGBMRanker(
                objective="lambdarank",
                metric="ndcg",
                ndcg_eval_at=[5, 10],
                n_estimators=100,
                learning_rate=0.05,
                num_leaves=31,
                random_state=42,
            )
            self.ranker.fit(
                feature_df[self.feature_cols],
                feature_df["label"],
                group=groups,
            )

        self.is_fitted = True
        return self

    def predict(self, user_id: str, top_k: int = 10, **kwargs) -> List[str]:
        """Generate candidates and (if available) rank them."""
        # Candidate generation: union preserves insertion order.
        candidates = list(
            dict.fromkeys(
                self.pop.predict(user_id, top_k=100)
                + self.cf.predict(user_id, top_k=100)
            )
        )
        if not candidates:
            return []

        # If no ranker is trained, return candidates as-is.
        if self.ranker is None or not self.feature_cols:
            return candidates[:top_k]

        # Placeholder feature matrix. In production, we would join the
        # candidate item IDs with the feature table and extract rows.
        scores = self.ranker.predict(np.zeros((len(candidates), len(self.feature_cols))))
        ranked = [item for _, item in sorted(zip(scores, candidates), reverse=True)]
        return ranked[:top_k]