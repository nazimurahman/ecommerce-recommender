"""
Small validation helpers used across modules.
"""

from __future__ import annotations

from typing import Iterable


def require_columns(df, columns: Iterable[str]) -> None:
    """Raise ValueError if any required column is missing."""
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")


def require_non_empty(df) -> None:
    """Raise ValueError if the DataFrame is empty."""
    if df.empty:
        raise ValueError("DataFrame is empty")