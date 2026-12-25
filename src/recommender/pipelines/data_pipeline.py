"""
Data pipeline: ingest -> inspect -> validate -> persist.

This is the entrypoint for the data stage. It returns a structured
summary that downstream stages consume.
"""

from __future__ import annotations

from typing import Any, Dict

from recommender.data.ingest import DataIngestor
from recommender.data.inspect import inspect_data
from recommender.data.validate import validate_data
from recommender.logging_config import get_logger

logger = get_logger(__name__)


def run_data_pipeline() -> Dict[str, Any]:
    """Run ingestion, inspection, and validation."""
    ingestor = DataIngestor()
    df = ingestor.ingest_interactions()

    profile = inspect_data(df)
    validation = validate_data(df)

    summary = {
        "rows": len(df),
        "profile": profile,
        "validation_passed": validation.passed,
        "validation_errors": validation.errors,
        "validation_warnings": validation.warnings,
    }
    logger.info("data_pipeline_complete", rows=summary["rows"], passed=validation.passed)
    return summary