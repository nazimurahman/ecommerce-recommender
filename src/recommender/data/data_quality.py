"""
Data quality metrics.

Validation is binary (pass/fail); data quality is continuous. We compute
a handful of scalar scores that can be tracked over time on dashboards:

- completeness: fraction of non-null cells across critical columns
- uniqueness: fraction of distinct rows
- validity: fraction of rows passing all field-level rules
- consistency: fraction of rows whose event_time is within range
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import pandas as pd

from recommender.constants import INTERACTION_COLUMNS, VALID_EVENT_TYPES


@dataclass
class DataQualityReport:
    """Numeric quality scores in [0, 1] plus row counts."""

    completeness: float
    uniqueness: float
    validity: float
    consistency: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "completeness": round(self.completeness, 4),
            "uniqueness": round(self.uniqueness, 4),
            "validity": round(self.validity, 4),
            "consistency": round(self.consistency, 4),
            "overall": round(
                (self.completeness + self.uniqueness + self.validity + self.consistency) / 4,
                4,
            ),
        }


def compute_quality(df: pd.DataFrame) -> DataQualityReport:
    """Compute data quality scores for an interactions DataFrame."""
    if df.empty:
        return DataQualityReport(0.0, 0.0, 0.0, 0.0)

    # Completeness: average non-null fraction across required columns.
    present = [c for c in INTERACTION_COLUMNS if c in df.columns]
    if present:
        completeness = float(df[present].notna().mean().mean())
    else:
        completeness = 0.0

    # Uniqueness: 1 - duplicate fraction.
    uniqueness = 1.0 - float(df.duplicated().mean())

    # Validity: fraction of rows with valid event types.
    if "event_type" in df.columns:
        valid_mask = df["event_type"].isin(VALID_EVENT_TYPES)
        validity = float(valid_mask.mean())
    else:
        validity = 0.0

    # Consistency: fraction of rows whose timestamp lies between the
    # dataset's minimum and maximum (always 1.0 if parseable, but useful
    # when we later compare against an expected date window).
    if "event_time" in df.columns:
        try:
            times = pd.to_datetime(df["event_time"], utc=True, errors="coerce")
            consistency = float(times.notna().mean())
        except Exception:
            consistency = 0.0
    else:
        consistency = 0.0

    return DataQualityReport(completeness, uniqueness, validity, consistency)