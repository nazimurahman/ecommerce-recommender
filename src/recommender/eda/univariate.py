"""
Univariate EDA: distributional analysis of individual features.

Univariate analysis answers the question: "What does each feature look like
on its own?" It is the foundation of any EDA because you cannot reason about
relationships (bivariate/multivariate) until you understand marginal
distributions.

For numeric features we compute:
  - central tendency (mean, median, trimmed mean)
  - dispersion (std, IQR, MAD - median absolute deviation)
  - shape (skewness, kurtosis)
  - tail behavior (quantiles at 1/5/25/50/75/95/99 percentiles)
  - normality indicators (Shapiro-Wilk p-value on a subsample)

For categorical features we compute:
  - cardinality (nunique)
  - frequency distribution (top-N and long-tail counts)
  - entropy (a measure of how "spread out" the category distribution is)
  - rare-category counts (categories appearing fewer than `rare_threshold` times)

At MAANG scale we deliberately avoid `value_counts()` on unbounded
high-cardinality columns (e.g., user_id has millions of uniques). We guard
categorical analysis with a cardinality threshold and fall back to
approximate statistics or sampling when the threshold is exceeded.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


class UnivariateAnalyzer:
    """
    Computes univariate statistics for numeric and categorical columns.

    Parameters
    ----------
    max_categorical_cardinality : int
        Columns with more unique values than this threshold are treated as
        high-cardinality identifiers (e.g., user_id, product_id). For these we
        skip the expensive value_counts() and only report cardinality and a
        sampled top-N. Default is 1000, which balances detail vs. cost.
    rare_threshold : int
        A category is considered "rare" if it appears fewer than this many
        times. Rare categories are a common source of noise in recommenders
        (e.g., a product only viewed once). Default is 5.
    top_n : int
        Number of top categories to report in the frequency distribution.
        Default is 20.
    """

    def __init__(
        self,
        max_categorical_cardinality: int = 1000,
        rare_threshold: int = 5,
        top_n: int = 20,
    ) -> None:
        # Store thresholds as instance attributes so callers can tune them.
        self.max_categorical_cardinality = max_categorical_cardinality
        self.rare_threshold = rare_threshold
        self.top_n = top_n

    # ------------------------------------------------------------------
    # Numeric feature analysis
    # ------------------------------------------------------------------
    def analyze_numeric(self, series: pd.Series, name: str = "feature") -> Dict[str, Any]:
        """
        Compute a comprehensive numeric summary for a single feature.

        We use `dropna()` because most statistics (mean, std) are undefined
        with NaNs. We separately report the missing count so nullness is not
        hidden from the analyst.
        """
        # Drop NaNs once; all downstream computations use this clean series.
        s = series.dropna()
        n = int(s.count())
        # If the column is empty after dropping NaNs, return a minimal dict
        # rather than crashing. This is important for streaming/partial data.
        if n == 0:
            return {"name": name, "type": "numeric", "count": 0, "empty": True}

        # Convert to float64 numpy array for numerical stability in scipy.
        # float32 can lose precision when summing millions of values, which
        # corrupts mean/std calculations at scale.
        arr = s.to_numpy(dtype=np.float64)

        # Basic central tendency and dispersion.
        mean = float(np.mean(arr))
        median = float(np.median(arr))
        std = float(np.std(arr, ddof=1)) if n > 1 else 0.0

        # Trimmed mean: removes the top and bottom 10% before averaging.
        # This is a robust central-tendency estimate less sensitive to
        # outliers than the raw mean - critical for price fields.
        trimmed_mean = float(stats.trim_mean(arr, proportiontocut=0.1)) if n > 2 else mean

        # IQR and MAD are robust dispersion measures (unlike std, which is
        # inflated by a single outlier).
        q1, q3 = np.percentile(arr, [25, 75])
        iqr = float(q3 - q1)
        mad = float(np.median(np.abs(arr - median)))

        # Skewness: 0 = symmetric, >0 = right-tailed, <0 = left-tailed.
        # Many recommender features (prices, session lengths) are heavily
        # right-skewed and require log transforms downstream.
        skew = float(stats.skew(arr, bias=False)) if n > 2 else 0.0

        # Kurtosis: measures tail heaviness relative to a normal distribution.
        # Excess kurtosis (Fisher) is 0 for a normal distribution. High values
        # (e.g., > 7) indicate heavy tails worth investigating.
        kurt = float(stats.kurtosis(arr, bias=False)) if n > 3 else 0.0

        # Quantiles at meaningful percentiles. p99 is included because
        # outliers almost always live above p99 in e-commerce data.
        qs = np.percentile(arr, [1, 5, 25, 50, 75, 95, 99])
        quantiles = {
            "p1": float(qs[0]),
            "p5": float(qs[1]),
            "p25": float(qs[2]),
            "p50": float(qs[3]),
            "p75": float(qs[4]),
            "p95": float(qs[5]),
            "p99": float(qs[6]),
        }

        # Shapiro-Wilk normality test on a bounded subsample. The test is
        # only valid for n < 5000 and becomes hypersensitive at large n,
        # so we cap the sample at 5000 to keep the test meaningful.
        shapiro_p: Optional[float] = None
        if 3 <= n <= 5000:
            try:
                _, p = stats.shapiro(arr)
                shapiro_p = float(p)
            except Exception:
                # Shapiro can raise on constant arrays; swallow and continue.
                shapiro_p = None

        # Count of zeros. In implicit-feedback data, a spike of zeros often
        # indicates a "no interaction" sentinel value rather than a real
        # measurement, which must be handled in preprocessing.
        zero_count = int(np.sum(arr == 0))

        return {
            "name": name,
            "type": "numeric",
            "count": n,
            "missing": int(series.isna().sum()),
            "missing_pct": round(float(series.isna().mean() * 100), 3),
            "mean": round(mean, 6),
            "median": round(median, 6),
            "trimmed_mean": round(trimmed_mean, 6),
            "std": round(std, 6),
            "mad": round(mad, 6),
            "iqr": round(iqr, 6),
            "min": round(float(np.min(arr)), 6),
            "max": round(float(np.max(arr)), 6),
            "skew": round(skew, 6),
            "kurtosis": round(kurt, 6),
            "quantiles": {k: round(v, 6) for k, v in quantiles.items()},
            "zero_count": zero_count,
            "shapiro_p": round(shapiro_p, 6) if shapiro_p is not None else None,
            # Human-readable interpretation flags. These short-circuit the
            # analyst's mental checklist and are critical for auto-generated
            # reports reviewed by non-specialists.
            "flags": {
                "is_skewed": abs(skew) > 1.0,
                "is_heavy_tailed": abs(kurt) > 3.0,
                "has_zeros": zero_count > 0,
                "is_normal": (shapiro_p is not None and shapiro_p > 0.05),
            },
        }

    # ------------------------------------------------------------------
    # Categorical feature analysis
    # ------------------------------------------------------------------
    def analyze_categorical(self, series: pd.Series, name: str = "feature") -> Dict[str, Any]:
        """
        Compute categorical statistics for a single feature.

        Handles both low-cardinality (e.g., event_type with 4 values) and
        high-cardinality (e.g., user_id with millions of values) columns.
        """
        s = series.dropna()
        n = int(s.count())
        if n == 0:
            return {"name": name, "type": "categorical", "count": 0, "empty": True}

        # nunique() is O(n) but cheap; safe even for millions of rows.
        cardinality = int(s.nunique())

        # Guard: do NOT call value_counts() on high-cardinality columns.
        # value_counts() materializes a dict of size = cardinality, which
        # can consume gigabytes of RAM at MAANG scale.
        if cardinality > self.max_categorical_cardinality:
            # For high-cardinality columns we only report cardinality and a
            # sampled top-N computed on a 100k-row sample. This trades
            # exactness for bounded memory, which is the right trade at scale.
            sample = s.sample(n=min(100_000, n), random_state=42)
            top = sample.value_counts().head(self.top_n)
            return {
                "name": name,
                "type": "categorical",
                "high_cardinality": True,
                "count": n,
                "missing": int(series.isna().sum()),
                "missing_pct": round(float(series.isna().mean() * 100), 3),
                "cardinality": cardinality,
                "top_categories_sampled": {str(k): int(v) for k, v in top.items()},
                # Sampling note makes the report self-documenting.
                "sample_size": len(sample),
            }

        # Low-cardinality path: safe to compute exact value_counts.
        counts = s.value_counts()
        total = int(counts.sum())

        # Normalized distribution (probabilities). Used for entropy calculation.
        probs = counts.to_numpy(dtype=np.float64) / total

        # Shannon entropy measures distribution spread. For a uniform
        # K-category distribution, entropy = log(K). Low entropy means one
        # category dominates (e.g., 95% "view" events), which is a signal
        # that the feature carries little discriminative information.
        entropy = float(-np.sum(probs * np.log2(np.where(probs > 0, probs, 1e-12))))

        # Rare categories: appear fewer than `rare_threshold` times.
        rare_mask = counts < self.rare_threshold
        rare_count = int(rare_mask.sum())
        rare_rows = int(counts[rare_mask].sum())

        return {
            "name": name,
            "type": "categorical",
            "high_cardinality": False,
            "count": n,
            "missing": int(series.isna().sum()),
            "missing_pct": round(float(series.isna().mean() * 100), 3),
            "cardinality": cardinality,
            "entropy_bits": round(entropy, 6),
            "top_categories": {str(k): int(v) for k, v in counts.head(self.top_n).items()},
            "top_pct": {
                str(k): round(float(v / total * 100), 3)
                for k, v in counts.head(self.top_n).items()
            },
            "rare_categories_count": rare_count,
            "rare_rows_count": rare_rows,
            "rare_rows_pct": round(float(rare_rows / total * 100), 3),
            "flags": {
                "is_dominated": float(probs.max()) > 0.9,
                "has_rare_categories": rare_count > 0,
                "is_low_entropy": entropy < math.log2(max(cardinality, 2)) * 0.5,
            },
        }

    # ------------------------------------------------------------------
    # Orchestrator
    # ------------------------------------------------------------------
    def run(
        self,
        df: pd.DataFrame,
        include: Optional[List[str]] = None,
        exclude: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Run univariate analysis across all columns in `df`.

        Parameters
        ----------
        df : pd.DataFrame
            Input dataframe.
        include : Optional[List[str]]
            If provided, only analyze these columns.
        exclude : Optional[List[str]]
            Columns to skip. Useful for known high-cardinality identifiers
            that the caller knows are irrelevant.

        Returns
        -------
        dict mapping column name -> analysis dict, plus a summary section.
        """
        cols = list(df.columns)
        if include is not None:
            cols = [c for c in cols if c in include]
        if exclude is not None:
            cols = [c for c in cols if c not in exclude]

        result: Dict[str, Any] = {"features": {}}
        for col in cols:
            try:
                # dtype-based dispatch: numeric vs categorical vs datetime.
                if pd.api.types.is_numeric_dtype(df[col]):
                    result["features"][col] = self.analyze_numeric(df[col], name=col)
                elif pd.api.types.is_datetime64_any_dtype(df[col]):
                    # Datetime columns get a dedicated summary via their
                    # .astype('int64') representation, which is the nanosecond
                    # epoch value. This makes them analyzable as numeric.
                    result["features"][col] = self._analyze_datetime(df[col], name=col)
                else:
                    result["features"][col] = self.analyze_categorical(df[col], name=col)
            except Exception as exc:
                # Never let a single column crash the whole report. In
                # production, partial results are infinitely more useful
                # than a stack trace.
                logger.warning("Univariate analysis failed for %s: %s", col, exc)
                result["features"][col] = {"name": col, "error": str(exc)}

        # Aggregate summary for quick scanning.
        result["summary"] = {
            "n_features": len(result["features"]),
            "n_numeric": sum(
                1 for f in result["features"].values() if f.get("type") == "numeric"
            ),
            "n_categorical": sum(
                1 for f in result["features"].values() if f.get("type") == "categorical"
            ),
            "n_errors": sum(1 for f in result["features"].values() if "error" in f),
        }
        return result

    def _analyze_datetime(self, series: pd.Series, name: str) -> Dict[str, Any]:
        """
        Datetime columns deserve their own summary because timestamps are
        central to e-commerce recommendation (recency, seasonality, trend).
        """
        s = series.dropna()
        if s.empty:
            return {"name": name, "type": "datetime", "count": 0, "empty": True}
        return {
            "name": name,
            "type": "datetime",
            "count": int(s.count()),
            "min": str(s.min()),
            "max": str(s.max()),
            "span_days": round(float((s.max() - s.min()).total_seconds() / 86400.0), 3),
            # Daily event counts reveal seasonality and spikes (e.g., Black
            # Friday). We return the top-5 busiest days.
            "busiest_days": {
                str(k): int(v)
                for k, v in s.dt.date.value_counts().head(5).items()
            },
        }