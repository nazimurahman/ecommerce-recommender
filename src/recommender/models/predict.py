"""
Inference pipeline: loads a serialized model and serves predictions.

This module is used by both the FastAPI service and batch jobs. Loading
the model once and reusing it avoids per-request deserialization cost.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import joblib

from recommender.logging_config import get_logger

logger = get_logger(__name__)


class RecommendationPredictor:
    """Wraps a serialized recommender with a predict API."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = Path(model_path)
        self.model = None
        self._load()

    def _load(self) -> None:
        """Load the model if the file exists."""
        if not self.model_path.exists():
            logger.warning("model_not_found", path=str(self.model_path))
            return
        self.model = joblib.load(self.model_path)
        logger.info("model_loaded", path=str(self.model_path))

    def predict(self, user_id: str, top_k: int = 10) -> List[str]:
        """Return top_k recommendations for a user."""
        if self.model is None:
            return []
        return self.model.predict(user_id, top_k=top_k)

    def batch_predict(self, user_ids: List[str], top_k: int = 10) -> Dict[str, List[str]]:
        """Predict for many users. Useful for offline batch scoring."""
        return {uid: self.predict(uid, top_k=top_k) for uid in user_ids}