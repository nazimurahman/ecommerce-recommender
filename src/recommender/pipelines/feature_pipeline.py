"""
Feature pipeline: preprocess -> outliers -> features -> persist.

Uses the FeaturePipeline class and writes the feature table to the
feature store so training and serving read identical values.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from recommender.config import config
from recommender.data.ingest import DataIngestor
from recommender.features.feature_engineering import FeaturePipeline
from recommender.features.feature_store import FeatureStore
from recommender.logging_config import get_logger

logger = get_logger(__name__)


def run_feature_pipeline(catalog: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Build features and persist them to the feature store."""
    raw = DataIngestor().ingest_interactions()
    features = FeaturePipeline(catalog_df=catalog).run(raw)

    store = FeatureStore(Path(config.paths.feature_store))
    store.write("interaction_features", features, version="v1")
    logger.info("feature_pipeline_complete", shape=features.shape)
    return features