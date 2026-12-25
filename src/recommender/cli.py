"""
Command-line interface.

Every pipeline stage is exposed as a subcommand so that CI/CD and
operators can invoke stages individually.
"""

from __future__ import annotations

from pathlib import Path

import click

from recommender.config import config
from recommender.data.ingest import DataIngestor
from recommender.eda.report import generate_eda_report
from recommender.features.feature_engineering import FeaturePipeline
from recommender.logging_config import configure_logging, get_logger
from recommender.models.evaluate import evaluate_model
from recommender.models.popularity import PopularityRecommender
from recommender.pipelines.data_pipeline import run_data_pipeline
from recommender.pipelines.feature_pipeline import run_feature_pipeline
from recommender.pipelines.training_pipeline import run_training_pipeline

logger = get_logger(__name__)


@click.group()
def cli() -> None:
    """E-Commerce Recommender System CLI."""
    configure_logging()


@cli.command()
def ingest() -> None:
    """Ingest raw data."""
    df = DataIngestor().ingest_interactions()
    click.echo(f"Ingested {len(df)} rows")


@cli.command()
def validate() -> None:
    """Validate raw data."""
    summary = run_data_pipeline()
    click.echo(f"Validation passed: {summary['validation_passed']}")


@cli.command()
def eda() -> None:
    """Generate EDA report."""
    df = DataIngestor().ingest_interactions()
    report = generate_eda_report(df, Path(config.paths.reports) / "eda")
    click.echo(f"EDA report generated: {len(report)} sections")


@cli.command()
def features() -> None:
    """Build feature table."""
    df = run_feature_pipeline()
    click.echo(f"Features built: {df.shape}")


@cli.command()
def train() -> None:
    """Train the full pipeline."""
    result = run_training_pipeline()
    click.echo(f"Training complete: {result['model_path']}")


@cli.command()
def evaluate() -> None:
    """Evaluate the popularity baseline."""
    df = DataIngestor().ingest_interactions()
    model = PopularityRecommender().fit(df)
    metrics = evaluate_model(model, df, k=10)
    click.echo(f"Metrics: {metrics}")


if __name__ == "__main__":
    cli()