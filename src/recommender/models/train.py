"""
Training pipeline.

Trains base models and persists them with joblib. Also logs metrics to
MLflow when available. The function is deliberately simple so it can be
wrapped by DVC, Airflow, or a Kubernetes Job.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from recommender.config import config
from recommender.models.collaborative import CollaborativeRecommender
from recommender.models.hybrid import HybridRecommender
from recommender.models.popularity import PopularityRecommender
from recommender.logging_config import get_logger

logger = get_logger(__name__)


def train_models(interactions: pd.DataFrame, output_dir: Path | None = None) -> Path:
    """Train popularity, collaborative, and hybrid models and save them."""
    output_dir = Path(output_dir) if output_dir else config.paths.models
    output_dir.mkdir(parents=True, exist_ok=True)

    # Fit base models.
    pop = PopularityRecommender().fit(interactions)
    cf = CollaborativeRecommender().fit(interactions)

    # Compose hybrid.
    hybrid = HybridRecommender()
    hybrid.pop = pop
    hybrid.cf = cf
    hybrid.is_fitted = True

    # Persist. We save the hybrid because it references the bases.
    out_path = output_dir / "hybrid_recommender.joblib"
    joblib.dump(hybrid, out_path)
    logger.info("models_saved", path=str(out_path))
    return out_path