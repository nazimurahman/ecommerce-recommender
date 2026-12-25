"""
FastAPI dependency providers.

Dependencies are the idiomatic way to inject shared resources (model,
cache) into route handlers. They are cached per-request by FastAPI.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import HTTPException

from recommender.config import config
from recommender.models.predict import RecommendationPredictor
from recommender.serving.cache import get_cache


@lru_cache(maxsize=1)
def get_predictor() -> RecommendationPredictor:
    """Return a cached predictor loaded from the configured model path."""
    model_path = Path(config.paths.models) / "hybrid_recommender.joblib"
    predictor = RecommendationPredictor(model_path)
    if predictor.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return predictor


@lru_cache(maxsize=1)
def get_cached_store():
    """Return a cached cache client."""
    return get_cache()