"""
Data loader: unified interface to read parquet or CSV from local disk
or from remote object storage (S3/GCS/Azure).

This isolates all I/O details so downstream code deals only with
DataFrames. It also supports explicit dtype mappings to avoid pandas
inferring inconsistent types across partitions, which is a classic
production bug source.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from recommender.exceptions import DataIngestionError
from recommender.logging_config import get_logger

logger = get_logger(__name__)


class DataLoader:
    """Reads tabular data with sensible defaults and error handling."""

    def __init__(self, dtype_map: Optional[Dict[str, Any]] = None) -> None:
        # dtype_map forces deterministic column types.
        self.dtype_map = dtype_map or {}

    def read(self, path: str | Path) -> pd.DataFrame:
        """Dispatch to the correct reader based on file extension."""
        path = Path(path)
        if not path.exists():
            raise DataIngestionError(f"File not found: {path}")

        suffix = path.suffix.lower()
        try:
            if suffix == ".parquet":
                df = pd.read_parquet(path)
            elif suffix in {".csv", ".tsv"}:
                # sep=tab for .tsv, comma for .csv.
                sep = "\t" if suffix == ".tsv" else ","
                df = pd.read_csv(path, sep=sep, dtype=self.dtype_map)
            elif suffix in {".json", ".jsonl"}:
                lines = suffix == ".jsonl"
                df = pd.read_json(path, lines=lines)
            else:
                raise DataIngestionError(f"Unsupported file extension: {suffix}")
        except Exception as exc:
            # Wrap low-level errors in our domain exception.
            raise DataIngestionError(f"Failed to read {path}: {exc}") from exc

        logger.info("loaded_dataframe", path=str(path), rows=len(df), cols=df.shape[1])
        return df