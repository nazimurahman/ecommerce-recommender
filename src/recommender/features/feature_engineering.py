"""
High-level feature pipeline.

This orchestrates preprocessing, outlier detection, and feature building
into a single reproducible call. Pipelines are the recommended way to
move data through transforms in production because they encapsulate the
exact sequence of operations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from recommender.data.preprocess import Preprocessor
from recommender.features.build_features import FeatureEngineer
from recommender.features.outlier_detection import detect_outliers
from recommender.logging_config import get_logger

logger = get_logger(__name__)


class FeaturePipeline:
    """End-to-end feature generation pipeline."""

    def __init__(
        self,
        catalog_df: Optional[pd.DataFrame] = None,
        outlier_features: Optional[list[str]] = None,
        outlier_contamination: float = 0.02,
    ) -> None:
        self.catalog_df = catalog_df
        # Default outlier features: price if present, else nothing.
        self.outlier_features = outlier_features or ["price"]
        self.outlier_contamination = outlier_contamination

    def run(self, raw_df: pd.DataFrame, output_path: Optional[Path] = None) -> pd.DataFrame:
        """
        Execute preprocessing -> outlier detection -> feature engineering.

        :param raw_df: raw interactions DataFrame.
        :param output_path: optional path to persist the feature table.
        :return: engineered feature DataFrame.
        """
        # Step 1: preprocess.
        preprocessed = Preprocessor().run(raw_df)

        # Step 2: outlier detection.
        with_outliers = detect_outliers(
            preprocessed,
            features=self.outlier_features,
            contamination=self.outlier_contamination,
        )

        # Step 3: feature engineering.
        features = FeatureEngineer(self.catalog_df).run(with_outliers)

        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            features.to_parquet(output_path)
            logger.info("features_persisted", path=str(output_path), shape=features.shape)

        return features