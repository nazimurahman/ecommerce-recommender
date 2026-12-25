"""
Real-time prediction helper.

The FastAPI endpoint delegates to this function. Keeping the business
logic here makes it unit-testable without spinning up the HTTP server.
"""

from __future__ import annotations

from typing import List

from recommender.models.predict import RecommendationPredictor


def predict_for_user(
    predictor: RecommendationPredictor,
    user_id: str,
    k: int = 10,
) -> List[str]:
    """Thin wrapper around predictor.predict for testability."""
    return predictor.predict(user_id, top_k=k)