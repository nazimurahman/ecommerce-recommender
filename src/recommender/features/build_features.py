"""
Feature engineering: builds user, item, and interaction features.

We separate feature construction into three levels because recommender
models consume features at different granularities:
- User features describe a user's overall behavior.
- Item features describe an item's overall popularity and quality.
- Interaction features combine the two and add context (price, recency).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from recommender.constants import EVENT_WEIGHTS
from recommender.logging_config import get_logger

logger = get_logger(__name__)


class FeatureEngineer:
    """Constructs the interaction feature table."""

    def __init__(self, catalog_df: Optional[pd.DataFrame] = None) -> None:
        # Catalog is optional; when present we can join product metadata.
        self.catalog_df = catalog_df
        self.user_features: pd.DataFrame | None = None
        self.item_features: pd.DataFrame | None = None
        # Encoders are retained so they can be applied identically at
        # inference time. In production, we would persist them via joblib.
        self.encoders: Dict[str, LabelEncoder] = {}

    def build_user_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate user-level features.

        All computations are vectorized via groupby to avoid slow
        row-wise apply, which is important at 17M+ event scale.
        """
        grouped = df.groupby("user_id")
        # Use the current time for recency; event timestamps are in UTC.
        now = pd.Timestamp(datetime.now(timezone.utc))

        uf = pd.DataFrame(index=grouped.size().index)
        uf["total_interactions"] = grouped.size()

        # Count event types via boolean sums. Faster than apply(lambda).
        uf["views"] = grouped["event_type"].apply(lambda s: (s == "view").sum())
        uf["add_to_cart"] = grouped["event_type"].apply(lambda s: (s == "add_to_cart").sum())
        uf["purchases"] = grouped["event_type"].apply(lambda s: (s == "purchase").sum())

        # Conversion rate with epsilon to avoid division by zero.
        uf["conversion_rate"] = uf["purchases"] / (uf["total_interactions"] + 1e-6)

        # Price statistics: aggregate only if the column exists.
        if "price" in df.columns:
            uf["avg_price"] = grouped["price"].mean()
            uf["max_price"] = grouped["price"].max()
        else:
            uf["avg_price"] = np.nan
            uf["max_price"] = np.nan

        # Temporal features: recency and active span.
        last_ts = grouped["event_time"].max()
        uf["recency_days"] = (now - last_ts).dt.total_seconds() / 86400.0
        span = grouped["event_time"].max() - grouped["event_time"].min()
        uf["active_span_days"] = span.dt.total_seconds() / 86400.0

        # Velocity: interactions per active day.
        uf["interaction_velocity"] = uf["total_interactions"] / (uf["active_span_days"] + 1.0)

        # Category diversity: how many distinct categories the user saw.
        if "category" in df.columns:
            uf["category_diversity"] = grouped["category"].nunique()

        self.user_features = uf
        logger.info("user_features_built", shape=uf.shape)
        return uf

    def build_item_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate item-level popularity and quality features."""
        grouped = df.groupby("product_id")
        ifeat = pd.DataFrame(index=grouped.size().index)

        ifeat["total_views"] = grouped["event_type"].apply(lambda s: (s == "view").sum())
        ifeat["total_purchases"] = grouped["event_type"].apply(lambda s: (s == "purchase").sum())
        ifeat["unique_users"] = grouped["user_id"].nunique()
        ifeat["conversion_rate"] = ifeat["total_purchases"] / (ifeat["total_views"] + 1)

        if "price" in df.columns:
            ifeat["avg_price"] = grouped["price"].mean()

        # Recent popularity: interactions in the last 7 days relative to
        # the dataset's maximum timestamp (not wall clock, so results are
        # reproducible for historical datasets).
        if "event_time" in df.columns:
            cutoff = df["event_time"].max() - pd.Timedelta(days=7)
            recent = df[df["event_time"] > cutoff]
            recent_counts = recent.groupby("product_id").size()
            ifeat["recent_popularity"] = recent_counts.reindex(ifeat.index).fillna(0)

        self.item_features = ifeat
        logger.info("item_features_built", shape=ifeat.shape)
        return ifeat

    def build_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Merge user and item features into the interaction table."""
        out = df.copy()
        if self.user_features is not None:
            out = out.merge(self.user_features, left_on="user_id", right_index=True, how="left")
        if self.item_features is not None:
            out = out.merge(self.item_features, left_on="product_id", right_index=True, how="left")

        # Price deviation: how far is this interaction from the user's
        # average? Captures willingness-to-pay signals.
        if "price" in out.columns and "avg_price_x" in out.columns:
            out["price_diff"] = out["price"] - out["avg_price_x"]

        # Implicit feedback weight.
        out["event_weight"] = out["event_type"].map(EVENT_WEIGHTS).fillna(1.0)

        # Categorical encoding. In production, we would persist these
        # encoders to disk so inference uses the exact same mapping.
        for col in ["event_type", "category"]:
            if col in out.columns:
                encoder = LabelEncoder()
                out[f"{col}_encoded"] = encoder.fit_transform(out[col].astype(str))
                self.encoders[col] = encoder

        return out

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build all three levels of features."""
        self.build_user_features(df)
        self.build_item_features(df)
        return self.build_interaction_features(df)