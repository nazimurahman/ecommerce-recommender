"""
Collaborative filtering via Non-negative Matrix Factorization.

We use NMF because:
- It produces interpretable non-negative factors.
- It handles implicit feedback (counts) naturally.
- It is fast enough for millions of interactions with scipy's implementation.

For larger scale, this would be replaced by implicit ALS or a neural
approach, but NMF is an excellent production baseline.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import NMF

from recommender.constants import EVENT_WEIGHTS
from recommender.models.base import BaseRecommender


class CollaborativeRecommender(BaseRecommender):
    """NMF-based collaborative filtering recommender."""

    def __init__(self, n_factors: int = 50, random_state: int = 42) -> None:
        self.n_factors = n_factors
        self.random_state = random_state
        # Mappings between string IDs and integer indices.
        self.user_to_idx: Dict[str, int] = {}
        self.item_to_idx: Dict[str, int] = {}
        self.reverse_items: Dict[int, str] = {}
        # Latent factor matrices.
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None

    def fit(self, interactions: pd.DataFrame, **kwargs) -> "CollaborativeRecommender":
        """Build the interaction matrix and fit NMF."""
        users = interactions["user_id"].unique()
        items = interactions["product_id"].unique()

        # Build bidirectional index maps.
        self.user_to_idx = {u: i for i, u in enumerate(users)}
        self.item_to_idx = {p: i for i, p in enumerate(items)}
        self.reverse_items = {i: p for p, i in self.item_to_idx.items()}

        # Weighted interaction values.
        weights = interactions["event_type"].map(EVENT_WEIGHTS).fillna(1.0).to_numpy()
        rows = interactions["user_id"].map(self.user_to_idx).to_numpy()
        cols = interactions["product_id"].map(self.item_to_idx).to_numpy()

        # Sparse matrix: shape users x items.
        matrix = csr_matrix((weights, (rows, cols)), shape=(len(users), len(items)))

        # NMF with deterministic init for reproducibility.
        nmf = NMF(
            n_components=self.n_factors,
            random_state=self.random_state,
            init="nndsvda",
            max_iter=200,
        )
        self.user_factors = nmf.fit_transform(matrix)
        # components_ is (n_factors, n_items); transpose to (n_items, n_factors).
        self.item_factors = nmf.components_.T
        return self

    def predict(self, user_id: str, top_k: int = 10, **kwargs) -> List[str]:
        """Score all items and return top-k for a known user."""
        if self.user_factors is None or user_id not in self.user_to_idx:
            # Cold-start user: no personalized signal.
            return []
        user_vector = self.user_factors[self.user_to_idx[user_id]]
        # Dot product yields scores for all items.
        scores = user_vector @ self.item_factors.T
        top_indices = np.argsort(scores)[-top_k:][::-1]
        return [self.reverse_items[i] for i in top_indices]