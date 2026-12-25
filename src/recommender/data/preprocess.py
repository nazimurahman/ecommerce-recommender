"""
Preprocessing: cleaning, sparsity filtering, temporal splitting.

Design principles:
- All operations are pure functions on copies to avoid mutating inputs.
- Temporal splitting is the default to avoid future-leakage, which is
  the single most common evaluation bug in recommender systems.
"""

from __future__ import annotations

from typing import Tuple

import pandas as pd

from recommender.config import config
from recommender.logging_config import get_logger

logger = get_logger(__name__)


class Preprocessor:
    """Cleans and prepares interactions for feature engineering."""

    def __init__(
        self,
        min_user_interactions: int | None = None,
        min_item_interactions: int | None = None,
        remove_duplicates: bool | None = None,
    ) -> None:
        # Fall back to configured defaults so callers can override per run.
        self.min_user_interactions = (
            min_user_interactions
            if min_user_interactions is not None
            else config.preprocessing.min_user_interactions
        )
        self.min_item_interactions = (
            min_item_interactions
            if min_item_interactions is not None
            else config.preprocessing.min_item_interactions
        )
        self.remove_duplicates = (
            remove_duplicates
            if remove_duplicates is not None
            else config.preprocessing.remove_duplicates
        )

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Basic cleaning: dedup, null removal, type normalization."""
        # Always copy so the caller's DataFrame is untouched.
        df = df.copy()

        if self.remove_duplicates:
            before = len(df)
            df = df.drop_duplicates()
            logger.info("duplicates_removed", count=before - len(df))

        # Drop rows missing any critical identifier.
        critical = [c for c in ["user_id", "product_id", "event_type"] if c in df.columns]
        if critical:
            df = df.dropna(subset=critical)

        # Normalize event_type to lowercase, stripped strings. This makes
        # "Purchase " and "purchase" equivalent.
        if "event_type" in df.columns:
            df["event_type"] = df["event_type"].astype(str).str.lower().str.strip()

        # Parse timestamps to UTC; drop rows we cannot parse.
        if "event_time" in df.columns:
            df["event_time"] = pd.to_datetime(df["event_time"], utc=True, errors="coerce")
            df = df.dropna(subset=["event_time"])

        return df

    def filter_sparse(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove users and items below interaction thresholds.

        Very sparse entities produce noisy embedding estimates and
        inflate memory usage without adding signal.
        """
        user_counts = df["user_id"].value_counts()
        item_counts = df["product_id"].value_counts()

        valid_users = user_counts[user_counts >= self.min_user_interactions].index
        valid_items = item_counts[item_counts >= self.min_item_interactions].index

        filtered = df[df["user_id"].isin(valid_users) & df["product_id"].isin(valid_items)]
        logger.info("sparse_filter", before=len(df), after=len(filtered))
        return filtered

    def split_temporal(
        self, df: pd.DataFrame, train_end: str, val_end: str
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split by time into train/val/test.

        We sort by timestamp first, then cut by explicit boundaries. This
        guarantees no future events leak into training.
        """
        df = df.sort_values("event_time")
        train_end_ts = pd.Timestamp(train_end, tz="UTC")
        val_end_ts = pd.Timestamp(val_end, tz="UTC")

        train = df[df["event_time"] <= train_end_ts]
        val = df[(df["event_time"] > train_end_ts) & (df["event_time"] <= val_end_ts)]
        test = df[df["event_time"] > val_end_ts]

        logger.info("temporal_split", train=len(train), val=len(val), test=len(test))
        return train, val, test

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """Full preprocessing sequence."""
        df = self.clean(df)
        df = self.filter_sparse(df)
        return df