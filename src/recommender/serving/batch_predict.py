"""
Batch prediction job.

Used for offline scoring: nightly jobs generate recommendations for all
active users and persist them to a table that the online service reads.
This pattern reduces online latency and enables precomputation.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd

from recommender.models.predict import RecommendationPredictor
from recommender.logging_config import get_logger

logger = get_logger(__name__)


def batch_predict(
    predictor: RecommendationPredictor,
    user_ids: List[str],
    top_k: int = 10,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Generate recommendations for a list of users and persist them."""
    rows = []
    for user_id in user_ids:
        recs = predictor.predict(user_id, top_k=top_k)
        for rank, item in enumerate(recs, start=1):
            rows.append({"user_id": user_id, "product_id": item, "rank": rank})
    df = pd.DataFrame(rows)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path)
        logger.info("batch_predict_saved", path=str(output_path), rows=len(df))
    return df