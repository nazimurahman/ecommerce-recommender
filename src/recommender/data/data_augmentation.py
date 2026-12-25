"""
Data augmentation for recommender systems.

Augmentation is used in two situations:
1. Cold-start: we synthesize plausible interactions for new users/items
   so that their embeddings are initialized sensibly.
2. Class imbalance: purchases are rare. We can oversample purchase events
   by duplicating them with small timestamp jitter (a standard trick in
   ranking models).

Important: augmentation must never leak into the test set. Callers are
responsible for applying it only to training data.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from recommender.logging_config import get_logger

logger = get_logger(__name__)


class DataAugmenter:
    """Augmentation utilities for interaction data."""

    def __init__(self, random_state: int = 42) -> None:
        # Seeded RNG ensures reproducible augmentations.
        self.rng = np.random.default_rng(random_state)

    def oversample_events(
        self, df: pd.DataFrame, event_type: str = "purchase", factor: int = 2
    ) -> pd.DataFrame:
        """
        Duplicate rows of a given event type `factor` times with jittered
        timestamps. Jitter prevents exact-duplicate detection downstream.
        """
        if "event_type" not in df.columns:
            return df
        subset = df[df["event_type"] == event_type]
        if subset.empty:
            return df

        # Repeat the subset `factor` times.
        copies = pd.concat([subset] * factor, ignore_index=True)

        # Jitter timestamps by up to 60 seconds to avoid exact duplicates.
        if "event_time" in copies.columns:
            jitter = pd.to_timedelta(self.rng.integers(-60, 60, size=len(copies)), unit="s")
            copies["event_time"] = copies["event_time"] + jitter

        augmented = pd.concat([df, copies], ignore_index=True)
        logger.info("oversampled", event_type=event_type, added=len(copies))
        return augmented

    def add_synthetic_users(
        self, df: pd.DataFrame, n_users: int = 10, interactions_per_user: int = 5
    ) -> pd.DataFrame:
        """
        Add synthetic users by sampling random items from the existing
        catalog. Useful for testing cold-start behavior.
        """
        if df.empty:
            return df
        items = df["product_id"].unique()
        rows = []
        for i in range(n_users):
            user_id = f"synthetic_user_{i}"
            chosen = self.rng.choice(items, size=interactions_per_user, replace=False)
            for item in chosen:
                rows.append(
                    {
                        "user_id": user_id,
                        "product_id": item,
                        "event_type": "view",
                        "event_time": df["event_time"].max(),
                    }
                )
        synthetic = pd.DataFrame(rows)
        return pd.concat([df, synthetic], ignore_index=True)