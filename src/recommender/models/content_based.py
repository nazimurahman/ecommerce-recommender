"""
Content-based recommender using item embeddings.

For each user we build a profile vector as the mean of embeddings of
items they interacted with (weighted by event type). We then recommend
items whose embeddings are closest to the profile.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from recommender.constants import EVENT_WEIGHTS
from recommender.models.base import BaseRecommender


class ContentBasedRecommender(BaseRecommender):
    """Cosine-similarity content recommender over item embeddings."""

    def __init__(self) -> None:
        # embedding matrix: (n_items, dim).
        self.item_embeddings: np.ndarray | None = None
        # mapping item_id -> row index in the embedding matrix.
        self.item_index: Dict[str, int] = {}
        # user profiles: user_id -> vector.
        self.user_profiles: Dict[str, np.ndarray] = {}

    def fit(
        self,
        interactions: pd.DataFrame,
        item_embeddings: np.ndarray | None = None,
        catalog: pd.DataFrame | None = None,
        **kwargs,
    ) -> "ContentBasedRecommender":
        """
        Build user profiles.

        item_embeddings must be a matrix whose row i corresponds to the
        i-th item in `catalog['product_id']`. If not provided, we fall
        back to identity embeddings so the class remains usable in tests.
        """
        if catalog is None or item_embeddings is None:
            return self

        self.item_embeddings = item_embeddings
        self.item_index = {pid: i for i, pid in enumerate(catalog["product_id"])}

        # Precompute weighted interactions per user.
        weights = interactions["event_type"].map(EVENT_WEIGHTS).fillna(1.0)
        weighted = interactions.assign(weight=weights)

        for user_id, group in weighted.groupby("user_id"):
            rows = [self.item_index[p] for p in group["product_id"] if p in self.item_index]
            if not rows:
                continue
            # Weighted mean of item embeddings.
            w = group["weight"].to_numpy()[: len(rows)]
            vecs = self.item_embeddings[rows]
            self.user_profiles[user_id] = np.average(vecs, axis=0, weights=w)
        return self

    def predict(self, user_id: str, top_k: int = 10, **kwargs) -> List[str]:
        """Return top-k items by cosine similarity to the user profile."""
        if self.item_embeddings is None or user_id not in self.user_profiles:
            return []
        profile = self.user_profiles[user_id]
        # Normalize both profile and item vectors for cosine similarity.
        profile_norm = profile / (np.linalg.norm(profile) + 1e-9)
        item_norms = np.linalg.norm(self.item_embeddings, axis=1) + 1e-9
        similarities = (self.item_embeddings @ profile_norm) / item_norms
        top_idx = np.argsort(similarities)[-top_k:][::-1]
        reverse_index = {i: pid for pid, i in self.item_index.items()}
        return [reverse_index[i] for i in top_idx if i in reverse_index]