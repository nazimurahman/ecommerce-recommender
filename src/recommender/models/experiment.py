"""
Experiment tracking with MLflow.

We log parameters, metrics, and artifacts for every training run. This
is essential for reproducibility and for comparing models across time.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict

from recommender.logging_config import get_logger

logger = get_logger(__name__)


@contextmanager
def mlflow_run(experiment_name: str, run_name: str | None = None):
    """
    Context manager that starts an MLflow run if MLflow is available.

    If MLflow is not installed or the tracking server is unreachable,
    the context manager becomes a no-op so the pipeline still runs.
    """
    try:
        import mlflow

        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=run_name):
            yield mlflow
    except Exception as exc:  # noqa: BLE001
        logger.warning("mlflow_unavailable", error=str(exc))

        class _Noop:
            def log_param(self, *_, **__):
                pass

            def log_metric(self, *_, **__):
                pass

            def log_artifact(self, *_, **__):
                pass

        yield _Noop()


def log_training_run(
    experiment_name: str,
    params: Dict[str, Any],
    metrics: Dict[str, float],
    artifact_path: str | None = None,
) -> None:
    """Log a training run to MLflow."""
    with mlflow_run(experiment_name) as mlflow:
        for key, value in params.items():
            mlflow.log_param(key, value)
        for key, value in metrics.items():
            mlflow.log_metric(key, float(value))
        if artifact_path:
            mlflow.log_artifact(artifact_path)