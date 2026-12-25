"""
EDA (Exploratory Data Analysis) package for the e-commerce recommender system.

This package exposes the primary entry points for running exploratory analysis
on interaction, catalog, and user data. All modules are designed to be
composable: each analyzer returns structured dictionaries that can be
serialized to JSON, persisted as parquet, or rendered into HTML reports.

The design follows the "analysis as code" principle: every analytical step is
deterministic (seeded), reproducible, and unit-testable, which is a hard
requirement in production ML systems at scale.
"""
from __future__ import annotations

# Re-export the top-level orchestrator so callers can do:
#     from recommender.eda import generate_eda_report
from recommender.eda.report import generate_eda_report

# Re-export individual analyzers for granular usage and testing.
from recommender.eda.univariate import UnivariateAnalyzer
from recommender.eda.bivariate import BivariateAnalyzer
from recommender.eda.multivariate import MultivariateAnalyzer
from recommender.eda.statistical_analysis import StatisticalAnalyzer
from recommender.eda.visualization import EDAVisualizer
from recommender.eda.auto_eda import AutoEDA

# __all__ controls what `from recommender.eda import *` exports.
# Explicit is better than implicit: it documents the public API surface.
__all__ = [
    "generate_eda_report",
    "UnivariateAnalyzer",
    "BivariateAnalyzer",
    "MultivariateAnalyzer",
    "StatisticalAnalyzer",
    "EDAVisualizer",
    "AutoEDA",
]