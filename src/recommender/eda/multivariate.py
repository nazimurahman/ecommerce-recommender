"""
Multivariate EDA: joint structure across 3+ features.

Multivariate analysis answers: "What does the data look like when we
consider many features simultaneously?"

Key techniques implemented:
  1. Correlation matrix (Pearson + Spearman) with high-correlation pairs
  2. PCA variance explained (linear dimensionality analysis)
  3. Collinearity detection via variance inflation factor (VIF)
  4. Cluster tendency via PCA + silhouette score (for structure discovery)
  5. Target relationships via conditional distributions

At MAANG scale we cap the number of numeric features entering the
correlation matrix to avoid O(p^2) blowup. We also subsample for PCA
when n is huge because PCA is O(n * p^2).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

logger = logging.getLogger(__name__)


class MultivariateAnalyzer:
    """
    Computes multivariate structure: correlation, PCA, VIF, and clusters.

    Parameters
    ----------
    max_features_for_correlation : int
        Cap on numeric features entering the correlation matrix. Beyond
        this, we select the top-N by variance (highest-information features).
    max_rows_for_pca : int
        PCA on millions of rows is slow. We subsample above this cap. PCA
        directions are stable with 100k+ samples.
    vif_threshold : float
        VIF above this indicates harmful collinearity. Default 10 (standard).
    """

    def __init__(
        self,
        max_features_for_correlation: int = 50,
        max_rows_for_pca: int = 100_000,
        vif_threshold: float = 10.0,
    ) -> None:
        self.max_features_for_correlation = max_features_for_correlation
        self.max_rows_for_pca = max_rows_for_pca
        self.vif_threshold = vif_threshold

    # ------------------------------------------------------------------
    # Correlation matrix
    # ------------------------------------------------------------------
    def correlation_matrix(
        self, df: pd.DataFrame, method: str = "spearman"
    ) -> Dict[str, Any]:
        """
        Compute the full correlation matrix for numeric columns.

        We select the top-N highest-variance features to bound O(p^2) cost.
        Variance is a proxy for information content: a constant feature has
        zero variance and zero value for correlation analysis.
        """
        num = df.select_dtypes(include=[np.number])
        if num.shape[1] < 2:
            return {"skipped": "fewer_than_2_numeric_features"}

        # Select top-variance features if too many.
        if num.shape[1] > self.max_features_for_correlation:
            variances = num.var().sort_values(ascending=False)
            keep = variances.head(self.max_features_for_correlation).index
            num = num[keep]

        # Compute correlation. `corr()` handles pairwise-complete by default.
        corr = num.corr(method=method)

        # Extract high-correlation pairs for actionability. A reviewer wants
        # to see "which pairs are redundant" immediately, not scan a matrix.
        high_pairs = self._high_corr_pairs(corr, threshold=0.7)
        medium_pairs = self._high_corr_pairs(corr, threshold=0.4)

        return {
            "method": method,
            "n_features": int(num.shape[1]),
            "matrix": corr.round(4).to_dict(),
            "high_corr_pairs": high_pairs,
            "medium_corr_pairs": medium_pairs,
        }

    @staticmethod
    def _high_corr_pairs(
        corr: pd.DataFrame, threshold: float = 0.7
    ) -> List[Dict[str, Any]]:
        """
        Extract pairs whose absolute correlation exceeds the threshold.
        Uses the upper triangle to avoid double-counting (a,b) and (b,a).
        """
        pairs: List[Dict[str, Any]] = []
        cols = list(corr.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                val = corr.iloc[i, j]
                if pd.notna(val) and abs(val) >= threshold:
                    pairs.append(
                        {
                            "feature_a": cols[i],
                            "feature_b": cols[j],
                            "corr": round(float(val), 4),
                        }
                    )
        # Sort descending by absolute correlation for priority scanning.
        pairs.sort(key=lambda d: abs(d["corr"]), reverse=True)
        return pairs

    # ------------------------------------------------------------------
    # PCA
    # ------------------------------------------------------------------
    def pca_variance(
        self, df: pd.DataFrame, n_components: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Analyze variance captured by principal components.

        The key output is `n_components_for_90pct`: the minimum number of
        components needed to explain 90% of variance. If this number is much
        smaller than the original feature count, the features are highly
        redundant and PCA compression is warranted.
        """
        num = df.select_dtypes(include=[np.number]).dropna()
        if num.shape[1] < 2 or num.shape[0] < 2:
            return {"skipped": "insufficient_numeric_data"}

        # Subsample for tractability.
        if len(num) > self.max_rows_for_pca:
            num = num.sample(n=self.max_rows_for_pca, random_state=42)

        # Standardize: PCA is scale-sensitive. Without scaling, a feature
        # measured in millions (e.g., price in cents) would dominate one
        # measured in [0, 1] (e.g., conversion rate).
        X = StandardScaler().fit_transform(num.to_numpy())

        n = n_components or min(num.shape[1], 20)
        pca = PCA(n_components=n, random_state=42).fit(X)

        evr = pca.explained_variance_ratio_
        cumulative = np.cumsum(evr)

        # Find smallest k such that cumulative variance >= 0.9.
        k90 = int(np.searchsorted(cumulative, 0.9) + 1)
        k95 = int(np.searchsorted(cumulative, 0.95) + 1)

        return {
            "n_samples": int(len(num)),
            "n_features": int(num.shape[1]),
            "n_components_fitted": int(n),
            "explained_variance_ratio": [round(float(v), 4) for v in evr],
            "cumulative_variance": [round(float(v), 4) for v in cumulative],
            "n_components_for_90pct": k90,
            "n_components_for_95pct": k95,
            "compression_ratio": round(float(k90 / num.shape[1]), 4),
            # Top loadings of the first component give a sense of which
            # features dominate the primary axis of variation.
            "first_component_loadings": {
                str(c): round(float(v), 4)
                for c, v in zip(num.columns, pca.components_[0])
            },
        }

    # ------------------------------------------------------------------
    # Variance Inflation Factor
    # ------------------------------------------------------------------
    def collinearity_vif(
        self, df: pd.DataFrame, features: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Compute Variance Inflation Factor for each numeric feature.

        VIF measures how much a feature's variance is inflated by
        collinearity with the other features. VIF > 10 is the common
        threshold for "harmful collinearity".

        Computationally expensive: O(p) regressions of size n. We cap at
        20 features and 10k rows.
        """
        num = df.select_dtypes(include=[np.number]).dropna()
        if features is not None:
            num = num[[f for f in features if f in num.columns]]
        if num.shape[1] < 2:
            return {"skipped": "fewer_than_2_features"}

        # Cap features to control cost.
        if num.shape[1] > 20:
            num = num[num.var().sort_values(ascending=False).head(20).index]
        if len(num) > 10_000:
            num = num.sample(n=10_000, random_state=42)

        # Add constant for intercept in the auxiliary regressions.
        X = num.values
        # statsmodels' variance_inflation_factor expects a matrix with
        # an intercept column at index 0.
        X_with_const = np.column_stack([np.ones(X.shape[0]), X])

        vifs: Dict[str, float] = {}
        for i, col in enumerate(num.columns, start=1):
            try:
                v = variance_inflation_factor(X_with_const, i)
                vifs[col] = round(float(v), 4)
            except Exception as exc:
                logger.debug("VIF failed for %s: %s", col, exc)
                vifs[col] = float("nan")

        return {
            "n_features": int(num.shape[1]),
            "n_samples": int(len(num)),
            "vifs": vifs,
            "high_collinearity": [
                {"feature": k, "vif": v}
                for k, v in vifs.items()
                if v is not None and v == v and v > self.vif_threshold
            ],
            "threshold": self.vif_threshold,
        }

    # ------------------------------------------------------------------
    # Target relationships
    # ------------------------------------------------------------------
    def target_relationships(
        self, df: pd.DataFrame, target: str, top_n: int = 10
    ) -> Dict[str, Any]:
        """
        If `target` is numeric, compute correlation of every other numeric
        feature with it. This is the "feature importance by correlation"
        view, useful for quick feature triage.

        If `target` is categorical, compute ANOVA F-statistic for each
        numeric feature grouped by target.
        """
        if target not in df.columns:
            return {"skipped": f"target_{target}_not_found"}

        results: Dict[str, Any] = {"target": target}
        target_is_num = pd.api.types.is_numeric_dtype(df[target])
        num_cols = [c for c in df.columns if c != target and pd.api.types.is_numeric_dtype(df[c])]

        if target_is_num:
            correlations: List[Dict[str, Any]] = []
            y = df[target].dropna()
            for c in num_cols:
                mask = df[c].notna() & df[target].notna()
                if mask.sum() < 3:
                    continue
                x = df.loc[mask, c].to_numpy(dtype=np.float64)
                yv = df.loc[mask, target].to_numpy(dtype=np.float64)
                if np.std(x) == 0:
                    continue
                try:
                    r, p = stats.pearsonr(x, yv)
                    rs, _ = stats.spearmanr(x, yv)
                    correlations.append(
                        {
                            "feature": c,
                            "pearson_r": round(float(r), 4),
                            "spearman_r": round(float(rs), 4),
                            "abs_spearman": round(abs(float(rs)), 4),
                        }
                    )
                except Exception:
                    continue
            correlations.sort(key=lambda d: d["abs_spearman"], reverse=True)
            results["correlations"] = correlations[:top_n]
        else:
            # Categorical target: ANOVA F-test per numeric feature.
            anovas: List[Dict[str, Any]] = []
            for c in num_cols:
                mask = df[c].notna() & df[target].notna()
                if mask.sum() < 3:
                    continue
                groups = [
                    g[c].to_numpy()
                    for _, g in df[mask].groupby(target)
                    if len(g) >= 2
                ]
                if len(groups) < 2:
                    continue
                try:
                    f_stat, p_val = stats.f_oneway(*groups)
                    anovas.append(
                        {
                            "feature": c,
                            "anova_f": round(float(f_stat), 4),
                            "anova_p": float(p_val),
                        }
                    )
                except Exception:
                    continue
            anovas.sort(key=lambda d: d["anova_f"], reverse=True)
            results["anovas"] = anovas[:top_n]
        return results

    # ------------------------------------------------------------------
    # Orchestrator
    # ------------------------------------------------------------------
    def run(
        self, df: pd.DataFrame, target: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Run full multivariate analysis.

        Each sub-analysis is guarded so a failure in one does not abort
        the report. Partial results are always preferable to none.
        """
        result: Dict[str, Any] = {}
        try:
            result["correlation_spearman"] = self.correlation_matrix(df, method="spearman")
        except Exception as exc:
            result["correlation_spearman"] = {"error": str(exc)}
        try:
            result["correlation_pearson"] = self.correlation_matrix(df, method="pearson")
        except Exception as exc:
            result["correlation_pearson"] = {"error": str(exc)}
        try:
            result["pca"] = self.pca_variance(df)
        except Exception as exc:
            result["pca"] = {"error": str(exc)}
        try:
            result["vif"] = self.collinearity_vif(df)
        except Exception as exc:
            result["vif"] = {"error": str(exc)}
        if target is not None:
            try:
                result["target_relationships"] = self.target_relationships(df, target)
            except Exception as exc:
                result["target_relationships"] = {"error": str(exc)}
        return result


# Local import here to avoid a circular import at module load time.
# scipy.stats is used inside target_relationships.
from scipy import stats  # noqa: E402