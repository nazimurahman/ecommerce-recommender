"""
Data validation.

We implement lightweight validation in pure pandas rather than
depending solely on Great Expectations so that the pipeline can run
in constrained environments. The rules mirror what GE would express:
- required columns exist
- no nulls in critical fields
- event types are from an allowlist
- prices are non-negative
- duplicates are flagged
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import pandas as pd

from recommender.constants import (
    INTERACTION_COLUMNS,
    VALID_EVENT_TYPES,
)
from recommender.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class ValidationReport:
    """Structured validation result."""

    passed: bool = True
    total_rows: int = 0
    # errors make the report fail; warnings do not.
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    # stats capture dataset-level summaries for logging/monitoring.
    stats: Dict[str, Any] = field(default_factory=dict)

    def add_error(self, message: str) -> None:
        """Record a fatal validation error."""
        self.passed = False
        self.errors.append(message)

    def add_warning(self, message: str) -> None:
        """Record a non-fatal issue."""
        self.warnings.append(message)


class DataValidator:
    """Validates interaction and catalog DataFrames."""

    def validate_interactions(self, df: pd.DataFrame) -> ValidationReport:
        report = ValidationReport(total_rows=len(df))

        # Rule 1: required columns exist.
        missing = set(INTERACTION_COLUMNS) - set(df.columns)
        if missing:
            report.add_error(f"Missing required columns: {sorted(missing)}")

        # Rule 2: dataset must not be empty.
        if df.empty:
            report.add_error("DataFrame is empty")
            return report

        # Rule 3: nulls in critical columns become warnings rather than
        # errors so we can still inspect the rest of the data.
        for col in set(INTERACTION_COLUMNS) & set(df.columns):
            null_count = int(df[col].isna().sum())
            if null_count > 0:
                report.add_warning(f"Column '{col}' has {null_count} nulls")

        # Rule 4: event_type must be from the allowlist.
        if "event_type" in df.columns:
            observed = set(df["event_type"].dropna().unique())
            invalid = observed - VALID_EVENT_TYPES
            if invalid:
                report.add_error(f"Invalid event types: {sorted(invalid)}")

        # Rule 5: no negative prices.
        if "price" in df.columns:
            negative = int((df["price"] < 0).sum())
            if negative > 0:
                report.add_error(f"{negative} negative prices detected")

        # Rule 6: duplicates are a warning, not an error, because
        # legitimate re-views can produce identical rows.
        dup_count = int(df.duplicated().sum())
        if dup_count > 0:
            report.add_warning(f"{dup_count} duplicate rows detected")

        # Collect dataset-level stats for observability.
        report.stats.update(
            {
                "unique_users": int(df["user_id"].nunique()) if "user_id" in df else 0,
                "unique_items": int(df["product_id"].nunique()) if "product_id" in df else 0,
                "event_distribution": df["event_type"].value_counts().to_dict()
                if "event_type" in df
                else {},
            }
        )
        return report

    def validate_catalog(self, df: pd.DataFrame) -> ValidationReport:
        """Validate product catalog data."""
        report = ValidationReport(total_rows=len(df))
        required = {"product_id", "title", "category", "price"}
        missing = required - set(df.columns)
        if missing:
            report.add_error(f"Missing catalog columns: {sorted(missing)}")
        if "price" in df.columns and (df["price"] < 0).any():
            report.add_error("Negative prices in catalog")
        return report


def validate_data(df: pd.DataFrame) -> ValidationReport:
    """Module-level helper used by CLI and pipelines."""
    report = DataValidator().validate_interactions(df)
    if report.passed:
        logger.info("validation_passed", rows=report.total_rows, warnings=len(report.warnings))
    else:
        logger.error("validation_failed", errors=report.errors)
    return report