"""
Statistical analysis utilities for EDA.

This module complements the descriptive analyzers with inferential tests:
  - Stationarity testing (ADF) for time-series-like features
  - Normality testing at scale (D'Agostino, Anderson-Darling)
  - Two-sample tests (Mann-Whitney U, Kolmogorov-Smirnov)
  - Multiple testing correction (Benjamini-Hochberg FDR)

At MAANG scale, running thousands of hypothesis tests inflates false
positives. We always apply FDR correction when reporting multiple tests.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller

logger = logging.getLogger(__name__)


class StatisticalAnalyzer:
    """
    Inferential statistics for EDA.

    All tests are seeded or deterministic. Tests are wrapped in try/except
    so a single numerical failure never aborts a report.
    """

    # ------------------------------------------------------------------
    # Normality tests
    # ------------------------------------------------------------------
    def normality_tests(self, series: pd.Series, sample_cap: int = 5000) -> Dict[str, Any]:
        """
        Run D'Agostino's K^2 and Anderson-Darling tests for normality.

        Shapiro-Wilk is the most powerful but only valid for n < 5000.
        D'Agostino is valid for larger n. Anderson-Darling is more sensitive
        to tail deviations. We report all three when feasible.
        """
        s = series.dropna()
        n = int(len(s))
        if n < 8:
            return {"n": n, "skipped": "too_few_samples"}

        arr = s.to_numpy(dtype=np.float64)
        # Subsample for Shapiro (validity limit).
        arr_sample = (
            arr
            if n <= sample_cap
            else np.random.default_rng(42).choice(arr, size=sample_cap, replace=False)
        )

        result: Dict[str, Any] = {"n": n, "sample_used_for_shapiro": len(arr_sample)}

        # Shapiro-Wilk: high power for small/medium samples.
        try:
            w, p = stats.shapiro(arr_sample)
            result["shapiro_w"] = round(float(w), 6)
            result["shapiro_p"] = float(p)
        except Exception as exc:
            logger.debug("Shapiro failed: %s", exc)

        # D'Agostino's K^2: valid for n > 20, robust to large n.
        if n > 20:
            try:
                k2, p = stats.normaltest(arr)
                result["dagostino_k2"] = round(float(k2), 6)
                result["dagostino_p"] = float(p)
            except Exception as exc:
                logger.debug("D'Agostino failed: %s", exc)

        # Anderson-Darling: sensitive to both center and tails.
        try:
            ad = stats.anderson(arr_sample, dist="norm")
            result["anderson_stat"] = round(float(ad.statistic), 6)
            # ad.critical_values is array at significance levels ad.significance_level
            result["anderson_critical_values"] = [
                round(float(v), 6) for v in ad.critical_values
            ]
            result["anderson_significance_levels"] = [
                float(v) for v in ad.significance_level
            ]
        except Exception as exc:
            logger.debug("Anderson-Darling failed: %s", exc)

        # Conclusion flag.
        result["is_normal"] = (
            result.get("shapiro_p") is not None and result["shapiro_p"] > 0.05
            and result.get("dagostino_p") is not None and result["dagostino_p"] > 0.05
        )
        return result

    # ------------------------------------------------------------------
    # Two-sample tests
    # ------------------------------------------------------------------
    def two_sample_tests(
        self, a: pd.Series, b: pd.Series, name_a: str = "a", name_b: str = "b"
    ) -> Dict[str, Any]:
        """
        Compare two samples using multiple tests.

        - Mann-Whitney U: non-parametric test of distributional shift
          (median differences). Robust to non-normality.
        - Kolmogorov-Smirnov: tests equality of full distributions, not
          just location. Catches scale/shape differences.
        - Welch's t-test: parametric, unequal-variance, on means.
        """
        x = a.dropna().to_numpy(dtype=np.float64)
        y = b.dropna().to_numpy(dtype=np.float64)
        if len(x) < 3 or len(y) < 3:
            return {"skipped": "too_few_samples"}

        result: Dict[str, Any] = {
            "n_a": int(len(x)),
            "n_b": int(len(y)),
            "mean_a": round(float(np.mean(x)), 6),
            "mean_b": round(float(np.mean(y)), 6),
            "median_a": round(float(np.median(x)), 6),
            "median_b": round(float(np.median(y)), 6),
        }

        try:
            u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
            result["mannwhitney_u"] = round(float(u), 6)
            result["mannwhitney_p"] = float(p)
            # Rank-biserial correlation as effect size: 0 = no difference,
            # 1 = perfect separation.
            rank_biserial = 1 - (2 * u) / (len(x) * len(y))
            result["rank_biserial"] = round(float(rank_biserial), 6)
        except Exception as exc:
            logger.debug("Mann-Whitney failed: %s", exc)

        try:
            ks_stat, ks_p = stats.ks_2samp(x, y)
            result["ks_stat"] = round(float(ks_stat), 6)
            result["ks_p"] = float(ks_p)
        except Exception as exc:
            logger.debug("KS failed: %s", exc)

        try:
            t_stat, t_p = stats.ttest_ind(x, y, equal_var=False)
            result["welch_t"] = round(float(t_stat), 6)
            result["welch_p"] = float(t_p)
        except Exception as exc:
            logger.debug("Welch t failed: %s", exc)

        return result

    # ------------------------------------------------------------------
    # Stationarity
    # ------------------------------------------------------------------
    def stationarity_test(self, series: pd.Series) -> Dict[str, Any]:
        """
        Augmented Dickey-Fuller test for unit root (non-stationarity).

        H0: series has a unit root (non-stationary).
        p < 0.05 => reject H0 => series is stationary.

        Important for time-aggregated features (daily order counts, etc.)
        because non-stationary features break time-series CV assumptions.
        """
        s = series.dropna()
        if len(s) < 20:
            return {"skipped": "too_few_samples"}

        try:
            adf_stat, adf_p, lags, nobs, crit, _ = adfuller(s.to_numpy(), autolag="AIC")
            return {
                "adf_stat": round(float(adf_stat), 6),
                "adf_p": float(adf_p),
                "lags_used": int(lags),
                "n_obs": int(nobs),
                "critical_values": {k: round(float(v), 6) for k, v in crit.items()},
                "is_stationary": bool(adf_p < 0.05),
            }
        except Exception as exc:
            logger.debug("ADF failed: %s", exc)
            return {"error": str(exc)}

    # ------------------------------------------------------------------
    # Multiple testing correction
    # ------------------------------------------------------------------
    @staticmethod
    def benjamini_hochberg(p_values: List[float], alpha: float = 0.05) -> Dict[str, Any]:
        """
        Apply Benjamini-Hochberg FDR correction.

        When running k hypothesis tests, the probability of at least one
        false positive grows with k. BH controls the expected proportion of
        false discoveries among rejections.

        Returns adjusted p-values and a boolean reject mask.
        """
        p = np.asarray(p_values, dtype=np.float64)
        n = len(p)
        if n == 0:
            return {"adjusted_p": [], "rejected": [], "alpha": alpha}

        # Sort ascending and compute BH adjusted values.
        order = np.argsort(p)
        ranked = p[order]
        adjusted = ranked * n / (np.arange(1, n + 1))
        # Enforce monotonicity from the top down (BH step-up procedure).
        adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
        adjusted = np.minimum(adjusted, 1.0)

        # Map back to original order.
        adj_full = np.empty(n)
        adj_full[order] = adjusted

        return {
            "adjusted_p": [round(float(v), 6) for v in adj_full],
            "rejected": [bool(v < alpha) for v in adj_full],
            "alpha": alpha,
            "n_tests": n,
            "n_rejected": int(np.sum(adj_full < alpha)),
        }

    # ------------------------------------------------------------------
    # Orchestrator
    # ------------------------------------------------------------------
    def run(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Run statistical tests on all numeric columns.

        Applies FDR correction across all normality p-values so we can
        reliably say which columns deviate from normality.
        """
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        results: Dict[str, Any] = {"normality": {}}
        p_values: List[float] = []
        p_columns: List[str] = []

        for c in num_cols:
            n_res = self.normality_tests(df[c])
            results["normality"][c] = n_res
            if "shapiro_p" in n_res:
                p_values.append(n_res["shapiro_p"])
                p_columns.append(c)

        # FDR correction across all normality tests.
        if p_values:
            fdr = self.benjamini_hochberg(p_values, alpha=0.05)
            results["normality_fdr"] = {
                "columns": p_columns,
                "adjusted_p": fdr["adjusted_p"],
                "rejected": fdr["rejected"],
                "n_rejected": fdr["n_rejected"],
            }
        return results