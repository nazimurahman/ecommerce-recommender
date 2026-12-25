"""
Metric utilities shared between evaluation and monitoring.
"""

from __future__ import annotations

from typing import List

import numpy as np


def mean_or_zero(values: List[float]) -> float:
    """Mean of a list, or 0.0 if the list is empty."""
    return float(np.mean(values)) if values else 0.0