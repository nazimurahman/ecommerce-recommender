"""
Feature selection.

We provide two complementary selectors:
- Variance threshold: drop near-constant features.
- Correlation pruning: drop one of a highly correlated pair.

These run before training and reduce overfitting, especially in tree
models where correlated features split importance.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd


class FeatureSelector:
    """Identifies redundant or uninformative features."""

    @staticmethod
    def variance_threshold(df: pd.DataFrame, threshold: float = 1e-6) -> List[str]:
        """Return numeric columns whose variance exceeds threshold."""
        numeric = df.select_dtypes(include=[np.number])
        variances = numeric.var()
        keep = variances[variances > threshold].index.tolist()
        return keep

    @staticmethod
    def prune_correlated(
        df: pd.DataFrame, threshold: float = 0.95
    ) -> tuple[List[str], List[str]]:
        """
        Return (kept_features, dropped_features).

        For each highly correlated pair we drop the second feature,
        preserving the first. This is order-dependent but deterministic.
        """
        numeric = df.select_dtypes(include=[np.number])
        corr = numeric.corr().abs()
        cols = corr.columns.tolist()
        dropped: set[str] = set()

        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                if cols[j] in dropped:
                    continue
                if corr.iloc[i, j] >= threshold:
                    dropped.add(cols[j])

        kept = [c for c in cols if c not in dropped]
        return kept, sorted(dropped)

    @staticmethod
    def select_by_importance(
        importances: np.ndarray, feature_names: List[str], top_k: int = 20
    ) -> List[str]:
        """Return the top-k features ranked by importance."""
        order = np.argsort(importances)[::-1][:top_k]
        return [feature_names[i] for i in order]