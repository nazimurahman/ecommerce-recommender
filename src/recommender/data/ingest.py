"""
Data ingestion.

Responsibilities:
- Locate raw files on disk.
- Register them with the DataVersioner so we know exactly which bytes
  we trained on.
- Generate synthetic data when the real dataset is missing so that
  development, tests, and CI never block on external downloads.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from recommender.config import config
from recommender.data.data_versioning import DataVersioner
from recommender.data.data_loader import DataLoader
from recommender.exceptions import DataIngestionError
from recommender.logging_config import get_logger

logger = get_logger(__name__)


class DataIngestor:
    """Ingests interactions and catalog data."""

    def __init__(self, raw_path: Optional[Path] = None) -> None:
        # Default to the configured raw directory.
        self.raw_path = Path(raw_path) if raw_path else config.paths.raw
        self.raw_path.mkdir(parents=True, exist_ok=True)
        self.versioner = DataVersioner()
        self.loader = DataLoader()

    def ingest_interactions(self, filename: str = "train.parquet") -> pd.DataFrame:
        """Load the primary interactions file or synthesize one."""
        file_path = self.raw_path / filename

        # If the file is missing, generate synthetic data so the pipeline
        # can run end-to-end without manual Kaggle downloads.
        if not file_path.exists():
            logger.warning("interactions_file_missing", path=str(file_path))
            return self._generate_synthetic_interactions(file_path)

        # Real data path: load, register version, return.
        df = self.loader.read(file_path)
        self.versioner.register(file_path, stage="raw")
        logger.info("ingested_interactions", rows=len(df))
        return df

    def ingest_catalog(self, filename: str = "products.parquet") -> Optional[pd.DataFrame]:
        """Load catalog data if present; return None otherwise."""
        file_path = self.raw_path / filename
        if not file_path.exists():
            logger.warning("catalog_file_missing", path=str(file_path))
            return None
        df = self.loader.read(file_path)
        self.versioner.register(file_path, stage="raw")
        return df

    def _generate_synthetic_interactions(self, out_path: Path) -> pd.DataFrame:
        """
        Build a deterministic synthetic dataset.

        Using a seeded numpy Generator ensures tests are reproducible and
        that repeated runs produce identical data, which is critical for
        model comparison.
        """
        rng = np.random.default_rng(config.project.random_seed)

        # Create a realistic-ish user/item population.
        users = [f"user_{i}" for i in range(2000)]
        items = [f"item_{i}" for i in range(500)]

        # Spread events over 30 days to allow temporal splitting.
        date_range = pd.date_range("2020-04-01", periods=30, freq="D", tz="UTC")

        # Sample event types with a realistic skew towards views.
        event_types = rng.choice(
            ["view", "wishlist", "add_to_cart", "purchase"],
            size=20000,
            p=[0.72, 0.08, 0.13, 0.07],
        )

        df = pd.DataFrame(
            {
                "user_id": rng.choice(users, size=20000),
                "product_id": rng.choice(items, size=20000),
                "event_type": event_types,
                # Random day assignment; hours are then offset.
                "event_time": rng.choice(date_range, size=20000)
                + pd.to_timedelta(rng.integers(0, 24, size=20000), unit="h"),
                "price": rng.uniform(5, 500, size=20000).round(2),
                "category": rng.choice(
                    ["electronics", "clothing", "books", "home", "sports"],
                    size=20000,
                ),
            }
        )

        # Persist so subsequent pipeline runs can skip generation.
        df.to_parquet(out_path)
        self.versioner.register(out_path, stage="synthetic")
        logger.info("generated_synthetic_data", path=str(out_path), rows=len(df))
        return df


def ingest_data() -> pd.DataFrame:
    """Convenience wrapper used by CLI and pipelines."""
    return DataIngestor().ingest_interactions()