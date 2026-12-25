"""
Hyperparameter tuning with Optuna.

Optuna is the de facto standard for hyperparameter optimization in
modern ML because of its efficient TPE sampler and pruning support.

We tune the LambdaMART ranker because it has the most impact on final
NDCG. Base models (popularity, NMF) have few impactful hyperparameters
and are cheap to fit, so we tune them less aggressively.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMRanker
from sklearn.model_selection import GroupKFold

from recommender.config import config
from recommender.logging_config import get_logger

logger = get_logger(__name__)
# Silence Optuna's per-trial logging; we log summaries ourselves.
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _objective(
    trial: optuna.Trial, X: pd.DataFrame, y: pd.Series, groups: np.ndarray
) -> float:
    """
    Objective function for one trial.

    We use GroupKFold to avoid leaking the same user across train and
    validation folds, which would inflate scores.
    """
    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [5, 10],
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 127),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "random_state": config.project.random_seed,
    }

    # Determine the number of folds based on unique groups.
    n_groups = len(np.unique(groups))
    n_splits = min(3, n_groups)
    if n_splits < 2:
        return 0.0

    scores = []
    gkf = GroupKFold(n_splits=n_splits)
    for train_idx, val_idx in gkf.split(X, y, groups):
        train_groups = (
            pd.Series(groups[train_idx]).value_counts().sort_index().to_numpy()
        )
        model = LGBMRanker(**params)
        model.fit(X.iloc[train_idx], y.iloc[train_idx], group=train_groups)
        preds = model.predict(X.iloc[val_idx])
        # Proxy metric: Pearson correlation between predictions and labels.
        if np.std(preds) == 0:
            scores.append(0.0)
        else:
            scores.append(float(np.corrcoef(preds, y.iloc[val_idx])[0, 1]))
    return float(np.mean(scores))


def tune_ranker(
    X: pd.DataFrame,
    y: pd.Series,
    groups: np.ndarray,
    n_trials: int = 50,
    timeout: int = 3600,
) -> Dict[str, Any]:
    """
    Run Optuna hyperparameter search.

    Returns a dict with best_params and best_value for logging.
    """
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=config.project.random_seed),
        pruner=optuna.pruners.MedianPruner(),
    )
    study.optimize(
        lambda trial: _objective(trial, X, y, groups),
        n_trials=n_trials,
        timeout=timeout,
    )
    logger.info("tuning_complete", best_value=study.best_value, params=study.best_trial.params)
    return {
        "best_params": study.best_trial.params,
        "best_value": study.best_value,
    }