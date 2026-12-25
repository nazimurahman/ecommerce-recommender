"""
Feature store abstraction.

A feature store centralizes feature computation and serving so that
training and inference read the same values. Even a lightweight
file-based store prevents train/serve skew, which is the most common
cause of silent production degradation in ML systems.

This implementation persists feature tables as Parquet keyed by
feature-set name and version.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from recommender.logging_config import get_logger

logger = get_logger(__name__)


class FeatureStore:
    """File-based feature store with versioned Parquet storage."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str, version: str) -> Path:
        # Layout: root / name / version / data.parquet
        return self.root / name / version / "data.parquet"

    def write(self, name: str, df: pd.DataFrame, version: str = "v1") -> Path:
        """Persist a feature set under a name and version."""
        path = self._path(name, version)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)
        logger.info("feature_store_write", name=name, version=version, rows=len(df))
        return path

    def read(self, name: str, version: str = "v1") -> Optional[pd.DataFrame]:
        """Read a feature set, returning None if it does not exist."""
        path = self._path(name, version)
        if not path.exists():
            logger.warning("feature_store_missing", name=name, version=version)
            return None
        return pd.read_parquet(path)

    def list_versions(self, name: str) -> list[str]:
        """List available versions for a feature set."""
        name_dir = self.root / name
        if not name_dir.exists():
            return []
        return sorted(p.name for p in name_dir.iterdir() if p.is_dir())