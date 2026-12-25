"""
Training pipeline: data -> features -> train -> register.

This orchestrates all upstream stages and registers the model with
metadata for governance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from recommender.config import config
from recommender.models.registry import ModelRegistry
from recommender.models.train import train_models
from recommender.pipelines.data_pipeline import run_data_pipeline
from recommender.pipelines.feature_pipeline import run_feature_pipeline
from recommender.logging_config import get_logger

logger = get_logger(__name__)


def run_training_pipeline() -> Dict[str, Any]:
    """End-to-end training run."""
    data_summary = run_data_pipeline()
    features = run_feature_pipeline()

    # Train on the raw interactions (the feature table is used by the
    # ranker, not by the base models).
    from recommender.data.ingest import DataIngestor

    raw = DataIngestor().ingest_interactions()
    model_path = train_models(raw, Path(config.paths.models))

    # Register the model.
    registry = ModelRegistry()
    registry.register(
        name="hybrid_recommender",
        version=config.project.version,
        artifact_path=model_path,
        metrics={},
    )

    logger.info("training_pipeline_complete", model=str(model_path))
    return {
        "data": data_summary,
        "features_shape": features.shape,
        "model_path": str(model_path),
    }