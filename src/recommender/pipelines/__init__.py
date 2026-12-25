"""End-to-end pipelines: training, inference, retraining, data, features, monitoring."""

from recommender.pipelines.training_pipeline import run_training_pipeline
from recommender.pipelines.inference_pipeline import run_inference_pipeline
from recommender.pipelines.retraining_pipeline import run_retraining_pipeline
from recommender.pipelines.data_pipeline import run_data_pipeline
from recommender.pipelines.feature_pipeline import run_feature_pipeline
from recommender.pipelines.monitoring_pipeline import run_monitoring_pipeline

__all__ = [
    "run_training_pipeline",
    "run_inference_pipeline",
    "run_retraining_pipeline",
    "run_data_pipeline",
    "run_feature_pipeline",
    "run_monitoring_pipeline",
]