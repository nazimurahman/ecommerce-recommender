"""
Typed configuration loader.

We use pydantic-settings to parse YAML configuration files into typed
objects. This catches configuration errors at startup rather than at
runtime, and gives IDE autocompletion for every config field.
"""

from __future__ import annotations

# Path and typing imports.
from pathlib import Path
from typing import Any, Dict

# YAML parsing.
import yaml

# Pydantic provides runtime validation and coercion.
from pydantic import BaseModel, Field

# Import our custom exception for invalid configuration.
from recommender.exceptions import ConfigurationError


class ProjectConfig(BaseModel):
    """Project-level metadata and reproducibility settings."""

    name: str = Field(default="ecommerce-recommender")
    version: str = Field(default="1.0.0")
    # Seed used everywhere randomness appears: numpy, sklearn, LightGBM,
    # Optuna. Keeping it centralized makes experiments reproducible.
    random_seed: int = Field(default=42)


class PathsConfig(BaseModel):
    """Filesystem layout. All paths are relative to the project root."""

    raw: Path = Field(default=Path("data/raw"))
    interim: Path = Field(default=Path("data/interim"))
    processed: Path = Field(default=Path("data/processed"))
    quarantine: Path = Field(default=Path("data/quarantine"))
    reports: Path = Field(default=Path("reports"))
    artifacts: Path = Field(default=Path("artifacts"))
    feature_store: Path = Field(default=Path("data/feature_store"))
    models: Path = Field(default=Path("artifacts/models"))


class DataConfig(BaseModel):
    """Data source configuration."""

    source: str = Field(default="kaggle_parquet")
    interactions_file: Path = Field(default=Path("data/raw/train.parquet"))
    validation_file: Path = Field(default=Path("data/raw/val.parquet"))
    test_file: Path = Field(default=Path("data/raw/test.parquet"))
    catalog_file: Path = Field(default=Path("data/raw/products.parquet"))
    timestamp_column: str = Field(default="event_time")
    user_id_column: str = Field(default="user_id")
    item_id_column: str = Field(default="product_id")
    event_type_column: str = Field(default="event_type")


class PreprocessingConfig(BaseModel):
    """Preprocessing thresholds and options."""

    min_user_interactions: int = Field(default=3, ge=1)
    min_item_interactions: int = Field(default=5, ge=1)
    remove_duplicates: bool = Field(default=True)
    handle_missing: str = Field(default="drop")
    outlier_strategy: str = Field(default="isolation_forest")
    outlier_contamination: float = Field(default=0.02, ge=0.0, le=1.0)


class ServingConfig(BaseModel):
    """FastAPI serving configuration."""

    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000, ge=1, le=65535)
    default_k: int = Field(default=10, ge=1, le=100)
    max_k: int = Field(default=100, ge=1, le=1000)
    cache_ttl: int = Field(default=300, ge=0)
    rate_limit: int = Field(default=100, ge=1)


class MonitoringConfig(BaseModel):
    """Monitoring thresholds and alert settings."""

    latency_p95_ms: int = Field(default=200, ge=1)
    drift_threshold_psi: float = Field(default=0.2, ge=0.0, le=1.0)
    alert_email: str = Field(default="ml-alerts@company.com")


class AppConfig(BaseModel):
    """Root configuration object aggregating all sub-configs."""

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    serving: ServingConfig = Field(default_factory=ServingConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)


def load_config(path: str | Path | None = None) -> AppConfig:
    """
    Load and validate configuration from a YAML file.

    If no path is given, we fall back to the default `configs/config.yaml`.
    If the file does not exist, we return default values so local
    development never blocks on configuration setup.
    """
    if path is None:
        path = Path("configs/config.yaml")
    path = Path(path)

    # If the config file is absent, build the default config object.
    # This is deliberate: tests and CI can run without shipping configs.
    if not path.exists():
        return AppConfig()

    try:
        raw: Dict[str, Any] = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML in {path}: {exc}") from exc

    # Pydantic validates every field and raises ValidationError on
    # mismatch. We wrap it in our domain exception.
    try:
        return AppConfig(**raw)
    except Exception as exc:
        raise ConfigurationError(f"Invalid configuration: {exc}") from exc


# Module-level singleton. Import this in modules that only need to read
# configuration and do not need dependency injection.
config: AppConfig = load_config()