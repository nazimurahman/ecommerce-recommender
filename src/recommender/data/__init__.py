"""
Data subpackage: ingestion, inspection, validation, preprocessing,
versioning, augmentation, and loading.

Re-exporting the main classes and functions here lets callers write:

    from recommender.data import DataIngestor, validate_data
"""

from recommender.data.ingest import DataIngestor, ingest_data
from recommender.data.inspect import DataInspector, inspect_data
from recommender.data.validate import DataValidator, validate_data

__all__ = [
    "DataIngestor",
    "ingest_data",
    "DataInspector",
    "inspect_data",
    "DataValidator",
    "validate_data",
]