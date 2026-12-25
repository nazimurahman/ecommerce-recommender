"""
Outlier detection using Isolation Forest.

We choose Isolation Forest because:
- It is unsupervised (we have no outlier labels).
- It scales to millions of rows.
- It handles mixed-signal numeric features without assuming a distribution.

Detected outliers are flagged rather than dropped. Downstream models can
choose to downweight them, which is safer than losing data.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from recommender.logging_config import get_logger

logger = get_logger(__name__)


class OutlierDetector:
    """Isolation Forest outlier detector with a fit/predict API."""

    def __init__(self, contamination: float = 0.02, random_state: int = 42) -> None:
        # contamination is the expected fraction of outliers. It controls
        # the model's decision threshold.
        self.contamination = contamination
        self.random_state = random_state
        self.model: IsolationForest | None = None

    def fit_detect(self, df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
        """
        Add `is_outlier` (bool) and `outlier_score` (float) columns.

        We return a copy rather than mutating in place to preserve the
        caller's data contract.
        """
        # Filter to numeric features that actually exist.
        usable = [
            f for f in features if f in df.columns and pd.api.types.is_numeric_dtype(df[f])
        ]
        df = df.copy()
        if not usable:
            logger.warning("no_numeric_features_for_outlier_detection")
            df["is_outlier"] = False
            df["outlier_score"] = 0.0
            return df

        # Median imputation: robust to outliers themselves.
        X = df[usable].fillna(df[usable].median())

        # Standardize so no single feature dominates distance.
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        self.model = IsolationForest(
            contamination=self.contamination,
            random_state=self.random_state,
            n_estimators=200,
        )
        self.model.fit(X_scaled)

        # predict returns 1 for inliers, -1 for outliers.
        predictions = self.model.predict(X_scaled)
        # decision_function returns anomaly scores (lower = more anomalous).
        scores = self.model.decision_function(X_scaled)

        df["is_outlier"] = predictions == -1
        df["outlier_score"] = scores
        logger.info(
            "outlier_detection_complete",
            outliers=int(df["is_outlier"].sum()),
            pct=round(float(df["is_outlier"].mean() * 100), 2),
        )
        return df

    def summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Return a summary of detected outliers."""
        if "is_outlier" not in df.columns:
            return {}
        return {
            "total": int(len(df)),
            "outliers": int(df["is_outlier"].sum()),
            "outlier_pct": round(float(df["is_outlier"].mean() * 100), 2),
            "score_stats": df["outlier_score"].describe().round(3).to_dict(),
        }


def detect_outliers(
    df: pd.DataFrame, features: List[str], contamination: float = 0.02
) -> pd.DataFrame:
    """Module-level convenience wrapper."""
    return OutlierDetector(contamination=contamination).fit_detect(df, features)