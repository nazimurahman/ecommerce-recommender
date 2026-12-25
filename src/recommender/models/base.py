"""
Abstract base class for all recommenders.

Every model implements `fit` and `predict`. This uniform interface lets
the serving layer and evaluation harness treat models interchangeably,
which is essential for A/B testing and ensemble methods.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

import pandas as pd


class BaseRecommender(ABC):
    """Common interface for recommendation models."""

    @abstractmethod
    def fit(self, interactions: pd.DataFrame, **kwargs) -> "BaseRecommender":
        """Train the model on interaction data. Returns self for chaining."""

    @abstractmethod
    def predict(self, user_id: str, top_k: int = 10, **kwargs) -> List[str]:
        """Return top_k item IDs for a user."""