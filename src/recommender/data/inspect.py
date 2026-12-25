"""
Data inspection: structural and statistical profiling of DataFrames.

Inspection answers: "What does this dataset look like?" It is distinct
from validation, which answers: "Does this dataset satisfy our rules?"
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from recommender.logging_config import get_logger

logger = get_logger(__name__)


class DataInspector:
    """Produces structured profile dictionaries for DataFrames."""

    def profile(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Return a dictionary capturing shape, dtypes, missingness, and
        cardinality. This is the data equivalent of `df.info()` but
        serializable to JSON for logging.
        """
        return {
            "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
            "columns": list(df.columns),
            # str(dtype) so the profile is JSON-serializable.
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            # Missingness as both count and percentage for quick triage.
            "missing": {
                col: {
                    "count": int(df[col].isna().sum()),
                    "pct": round(float(df[col].isna().mean() * 100), 2),
                }
                for col in df.columns
            },
            # Cardinality: useful for spotting ID columns vs categories.
            "nunique": {col: int(df[col].nunique()) for col in df.columns},
            # Memory footprint helps spot inefficient object columns.
            "memory_usage_mb": round(df.memory_usage(deep=True).sum() / 1e6, 2),
        }

    def numeric_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Return describe() for numeric columns rounded for readability."""
        numeric = df.select_dtypes(include=["number"])
        if numeric.empty:
            return {}
        return numeric.describe().round(3).to_dict()

    def detect_schema_drift(
        self, current: pd.DataFrame, reference: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Compare current columns and dtypes against a reference schema.
        Useful for catching upstream data source changes.
        """
        current_cols = set(current.columns)
        reference_cols = set(reference.columns)
        return {
            "added_columns": sorted(current_cols - reference_cols),
            "removed_columns": sorted(reference_cols - current_cols),
            "dtype_changes": {
                col: {
                    "reference": str(reference[col].dtype),
                    "current": str(current[col].dtype),
                }
                for col in current_cols & reference_cols
                if reference[col].dtype != current[col].dtype
            },
        }


def inspect_data(df: pd.DataFrame) -> Dict[str, Any]:
    """Module-level entry point used by CLI and pipelines."""
    profile = DataInspector().profile(df)
    logger.info("inspected_data", rows=profile["shape"]["rows"], cols=profile["shape"]["columns"])
    return profile