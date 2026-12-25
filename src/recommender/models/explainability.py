"""
Model explainability.

Two kinds of explanations:
1. Feature importance from tree models (global).
2. SHAP values for individual predictions (local).

We expose both so that product teams can answer "why did this user get
this recommendation?" which is increasingly a compliance requirement.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd


def permutation_importance(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    metric_fn,
    n_repeats: int = 5,
    random_state: int = 42,
) -> Dict[str, float]:
    """
    Permutation importance: shuffle each column and measure metric drop.

    Model-agnostic and works for any recommender.
    """
    rng = np.random.default_rng(random_state)
    baseline = metric_fn(y, model.predict(X))

    importances: Dict[str, float] = {}
    for col in X.columns:
        drops = []
        for _ in range(n_repeats):
            permuted = X.copy()
            permuted[col] = rng.permutation(permuted[col].to_numpy())
            score = metric_fn(y, model.predict(permuted))
            drops.append(baseline - score)
        importances[col] = float(np.mean(drops))
    return importances


def tree_feature_importance(model, feature_names: List[str]) -> Dict[str, float]:
    """Extract split-based importance from a tree model."""
    if not hasattr(model, "feature_importances_"):
        return {}
    importances = model.feature_importances_
    return {name: float(imp) for name, imp in zip(feature_names, importances)}


def explain_single_prediction(
    model, feature_row: pd.DataFrame, feature_names: List[str]
) -> Dict[str, Any]:
    """
    Local explanation for one prediction.

    If SHAP is installed, use TreeExplainer; otherwise fall back to
    feature values as a coarse explanation.
    """
    try:
        import shap

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(feature_row)
        return {
            "feature_names": feature_names,
            "shap_values": shap_values.tolist(),
        }
    except Exception:
        return {
            "feature_names": feature_names,
            "raw_values": feature_row.iloc[0].to_dict(),
        }