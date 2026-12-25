"""
Data drift detection using PSI and KS tests.

PSI (Population Stability Index) quantifies how much a feature's
distribution shifted between reference and current data. Thresholds:
- PSI < 0.1: no significant shift.
- 0.1 <= PSI < 0.2: monitor.
- 0.2 <= PSI < 0.3: warning.
- PSI >= 0.3: retrain candidate.

KS (Kolmogorov-Smirnov) is a complementary statistical test.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from recommender.constants import PSI_RETRAIN_THRESHOLD, PSI_WARNING_THRESHOLD


def calculate_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute PSI between two 1D distributions."""
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    # Shared bin edges so percentages are comparable.
    edges = np.histogram_bin_edges(np.concatenate([expected, actual]), bins=bins)
    exp_hist, _ = np.histogram(expected, bins=edges)
    act_hist, _ = np.histogram(actual, bins=edges)

    # Add epsilon to avoid log(0).
    exp_pct = (exp_hist + 1e-10) / (exp_hist.sum() + 1e-10 * bins)
    act_pct = (act_hist + 1e-10) / (act_hist.sum() + 1e-10 * bins)

    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def detect_data_drift(
    current: pd.DataFrame,
    reference: pd.DataFrame,
    features: list[str] | None = None,
) -> Dict[str, Dict[str, float]]:
    """
    Detect drift across numeric features.

    Returns a dict: feature -> {"psi": float, "ks_stat": float, "alert": str}.
    """
    features = features or [
        c for c in current.columns if pd.api.types.is_numeric_dtype(current[c])
    ]
    report: Dict[str, Dict[str, float]] = {}
    for feature in features:
        if feature not in current.columns or feature not in reference.columns:
            continue
        ref_values = reference[feature].to_numpy(dtype=float)
        cur_values = current[feature].to_numpy(dtype=float)
        psi = calculate_psi(ref_values, cur_values)
        ks_stat, _ = ks_2samp(ref_values, cur_values)
        report[feature] = {
            "psi": round(psi, 4),
            "ks_stat": round(float(ks_stat), 4),
            "alert": get_drift_alert_level(psi),
        }
    return report


def get_drift_alert_level(psi: float) -> str:
    """Map a PSI value to an alert level."""
    if psi < 0.1:
        return "normal"
    if psi < PSI_WARNING_THRESHOLD:
        return "monitor"
    if psi < PSI_RETRAIN_THRESHOLD:
        return "warning"
    return "retrain"