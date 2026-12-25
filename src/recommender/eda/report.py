"""
Top-level EDA report orchestrator.

This is the single entry point that the CLI (`make eda`) and notebooks call.
It combines the AutoEDA pipeline with persistence conventions aligned to the
project's artifact layout.

Responsibilities:
  1. Load the data (via the same DataIngestor the rest of the pipeline uses,
     so EDA sees exactly what training will see - no "analysis skew").
  2. Optionally run preprocessing first so EDA reflects production data.
  3. Run AutoEDA (univariate + bivariate + multivariate + statistical + plots).
  4. Persist a JSON artifact with metadata so downstream tools (MLflow, DVC,
     dashboards) can consume it programmatically.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from recommender.config import config
from recommender.eda.auto_eda import AutoEDA

logger = logging.getLogger(__name__)


def generate_eda_report(
    df: Optional[pd.DataFrame] = None,
    output_dir: Optional[Path] = None,
    target: Optional[str] = None,
    sample_size: Optional[int] = None,
    generate_plots: bool = True,
    preprocess: bool = False,
) -> Dict[str, Any]:
    """
    Generate a full EDA report.

    Parameters
    ----------
    df : Optional[pd.DataFrame]
        The dataframe to analyze. If None, data is loaded via DataIngestor
        using the configured raw path.
    output_dir : Optional[Path]
        Where to write JSON + HTML + plots. Defaults to
        `<config.PATHS.reports>/eda`.
    target : Optional[str]
        Optional target column for supervised EDA (correlations and ANOVA
        against this target).
    sample_size : Optional[int]
        If set, sample the dataframe to this size before analysis.
    generate_plots : bool
        Whether to render and save PNG plots.
    preprocess : bool
        If True, run the project Preprocessor before EDA so the report
        reflects cleaned data. Default False (analyze raw data).

    Returns
    -------
    dict : the report dict (also persisted to disk).
    """
    # Resolve output directory.
    output_dir = Path(output_dir) if output_dir is not None else Path(config.PATHS.reports) / "eda"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data if not provided.
    if df is None:
        # Import here to avoid a hard dependency when a DataFrame is passed.
        from recommender.data.ingest import DataIngestor

        df = DataIngestor().ingest_kaggle_parquet()

    # Optionally preprocess to mirror production data.
    if preprocess:
        from recommender.data.preprocess import Preprocessor

        df = Preprocessor().run(df)

    # Run AutoEDA.
    auto = AutoEDA(
        output_dir=output_dir,
        sample_size=sample_size,
    )
    report = auto.run(df, target=target, generate_plots=generate_plots)

    # Write a small manifest for downstream tooling.
    manifest_path = output_dir / "manifest.json"
    manifest = {
        "report_json": str(output_dir / "eda_report.json"),
        "report_html": str(output_dir / "eda_report.html"),
        "plots_dir": str(output_dir / "plots"),
        "n_rows": int(len(df)),
        "n_columns": int(len(df.columns)),
        "target": target,
        "preprocessed": preprocess,
        "sample_size": sample_size,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    logger.info("EDA manifest written to %s", manifest_path)

    return report