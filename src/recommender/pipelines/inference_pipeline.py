"""
Inference pipeline: load model -> score users -> persist results.

Used by batch scoring jobs and by the API at startup.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from recommender.config import config
from recommender.models.predict import RecommendationPredictor
from recommender.serving.batch_predict import batch_predict
from recommender.logging_config import get_logger

logger = get_logger(__name__)


def run_inference_pipeline(user_ids: List[str], top_k: int = 10) -> Dict[str, Any]:
    """Score users in batch."""
    model_path = Path(config.paths.models) / "hybrid_recommender.joblib"
    predictor = RecommendationPredictor(model_path)
    output_path = Path(config.paths.artifacts) / "recommendations" / "batch.parquet"
    df = batch_predict(predictor, user_ids, top_k=top_k, output_path=output_path)
    logger.info("inference_pipeline_complete", rows=len(df))
    return {"rows": len(df), "output": str(output_path)}