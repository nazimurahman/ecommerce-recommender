"""
Evaluation metrics and harness.

We implement the standard offline ranking metrics:
- Precision@K: fraction of top-K recommendations that are relevant.
- Recall@K: fraction of relevant items that appear in top-K.
- NDCG@K: position-weighted relevance, the primary metric for ranking.
- Hit Rate@K: whether any relevant item appears in top-K.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import ndcg_score


def precision_at_k(actual: List[str], predicted: List[str], k: int = 10) -> float:
    """Fraction of predicted items that are in the actual set."""
    predicted = predicted[:k]
    if not predicted:
        return 0.0
    hits = len(set(actual) & set(predicted))
    return hits / len(predicted)


def recall_at_k(actual: List[str], predicted: List[str], k: int = 10) -> float:
    """Fraction of actual items that appear in the top-K predictions."""
    predicted = predicted[:k]
    if not actual:
        return 0.0
    hits = len(set(actual) & set(predicted))
    return hits / len(actual)


def ndcg_at_k(actual: List[str], predicted: List[str], k: int = 10) -> float:
    """Normalized Discounted Cumulative Gain at K."""
    if not actual or not predicted:
        return 0.0
    actual_set = set(actual)
    # Binary relevance: 1 if item in actual set, else 0.
    relevance = [1 if item in actual_set else 0 for item in predicted[:k]]
    if sum(relevance) == 0:
        return 0.0
    # ndcg_score expects 2D arrays: (n_samples, n_items).
    return float(ndcg_score([relevance], [relevance], k=k))


def hit_rate_at_k(actual: List[str], predicted: List[str], k: int = 10) -> float:
    """1 if any actual item appears in top-K, else 0."""
    return 1.0 if set(actual) & set(predicted[:k]) else 0.0


def evaluate_model(model, test_df: pd.DataFrame, k: int = 10) -> Dict[str, float]:
    """
    Evaluate a model on held-out data.

    For each user we take their purchases as ground truth and compute
    the average metrics across users.
    """
    metrics = {"precision": [], "recall": [], "ndcg": [], "hit_rate": []}
    for user_id, group in test_df.groupby("user_id"):
        actual = group[group["event_type"] == "purchase"]["product_id"].tolist()
        if not actual:
            continue
        predicted = model.predict(user_id, top_k=k)
        metrics["precision"].append(precision_at_k(actual, predicted, k))
        metrics["recall"].append(recall_at_k(actual, predicted, k))
        metrics["ndcg"].append(ndcg_at_k(actual, predicted, k))
        metrics["hit_rate"].append(hit_rate_at_k(actual, predicted, k))

    # Guard against empty metrics (no purchases in test set).
    return {
        name: float(np.mean(values)) if values else 0.0
        for name, values in metrics.items()
    }