"""
Bivariate EDA: pairwise relationship analysis between features.

Bivariate analysis answers: "How do two features move together?"

Three relationship types are handled:
  1. numeric-numeric  -> Pearson + Spearman correlation, mutual information
  2. numeric-categorical -> grouped statistics, ANOVA F-test, effect size
  3. categorical-categorical -> contingency table, chi-squared, Cramer's V

At MAANG scale we always report BOTH Pearson and Spearman because:
  - Pearson assumes linearity and is sensitive to outliers.
  - Spearman is rank-based and robust, capturing monotonic (not just linear)
    relationships. For heavily skewed recommender features, Spearman is
    usually the more trustworthy signal.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

logger = logging.getLogger(__name__)


class BivariateAnalyzer:
    """
    Computes pairwise relationships between all feature pairs.

    Parameters
    ----------
    max_pairs : int
        Hard cap on the number of pairs analyzed. With 100 columns you get
        4950 pairs; with 500 columns you get 124,750 pairs, which is
        intractable. Default 5000 gives a sensible ceiling.
    corr_methods : List[str]
        Correlation methods to compute for numeric pairs. Default includes
        both Pearson and Spearman.
    """

    def __init__(
        self,
        max_pairs: int = 5000,
        corr_methods: Optional[List[str]] = None,
    ) -> None:
        self.max_pairs = max_pairs
        self.corr_methods = corr_methods or ["pearson", "spearman"]

    # ------------------------------------------------------------------
    # Numeric vs numeric
    # ------------------------------------------------------------------
    def numeric_numeric(
        self, a: pd.Series, b: pd.Series, name_a: str = "a", name_b: str = "b"
    ) -> Dict[str, Any]:
        """
        Compute correlation between two numeric features.

        We use pairwise complete observations (dropna on both) because
        pairwise-complete is the standard approach for correlation matrices
        with missing data. Listwise deletion would discard too many rows.
        """
        # Align on common non-null indices.
        mask = a.notna() & b.notna()
        n = int(mask.sum())
        if n < 3:
            return {"kind": "num-num", "n": n, "skipped": "insufficient_data"}

        x = a[mask].to_numpy(dtype=np.float64)
        y = b[mask].to_numpy(dtype=np.float64)

        # Guard against constant arrays: correlations are undefined and
        # scipy returns NaN. We short-circuit with an explicit flag.
        if np.std(x) == 0 or np.std(y) == 0:
            return {"kind": "num-num", "n": n, "skipped": "constant_feature"}

        result: Dict[str, Any] = {"kind": "num-num", "n": n}

        # Pearson: linear correlation. Sensitive to outliers but the
        # canonical measure everyone understands.
        if "pearson" in self.corr_methods:
            r, p = stats.pearsonr(x, y)
            result["pearson_r"] = round(float(r), 6)
            result["pearson_p"] = float(p)

        # Spearman: rank correlation. Robust to outliers and captures
        # monotonic relationships. Preferred for skewed features.
        if "spearman" in self.corr_methods:
            r, p = stats.spearmanr(x, y)
            result["spearman_r"] = round(float(r), 6)
            result["spearman_p"] = float(p)

        # Kendall's tau: another rank correlation, more robust than Spearman
        # for small samples but O(n log n) vs Spearman's O(n log n) via sort.
        # We skip it for large n to control cost.
        if n <= 10_000:
            r, p = stats.kendalltau(x, y)
            result["kendall_tau"] = round(float(r), 6)
            result["kendall_p"] = float(p)

        # Mutual information: captures NON-LINEAR dependence. This is the
        # key addition over correlation - two features can have zero
        # Pearson correlation yet be strongly dependent (e.g., y = x^2).
        # We use a subsample cap because MI is O(n * k) where k is the
        # number of neighbors in the k-NN estimator.
        try:
            mi_sample = min(n, 5000)
            idx = np.random.default_rng(42).choice(n, size=mi_sample, replace=False)
            mi = mutual_info_regression(
                x[idx].reshape(-1, 1), y[idx], random_state=42
            )[0]
            result["mutual_info"] = round(float(mi), 6)
        except Exception as exc:
            logger.debug("MI failed for %s vs %s: %s", name_a, name_b, exc)

        # Interpretation flags.
        r_val = result.get("spearman_r", result.get("pearson_r", 0.0)) or 0.0
        result["flags"] = {
            "strong_linear": abs(r_val) > 0.7,
            "moderate_linear": 0.3 < abs(r_val) <= 0.7,
            "weak_linear": abs(r_val) <= 0.3,
            "non_linear_signal": result.get("mutual_info", 0) > 0.1
            and abs(r_val) < 0.3,
        }
        return result

    # ------------------------------------------------------------------
    # Numeric vs categorical
    # ------------------------------------------------------------------
    def numeric_categorical(
        self, num: pd.Series, cat: pd.Series, name_num: str = "num", name_cat: str = "cat"
    ) -> Dict[str, Any]:
        """
        Compare a numeric feature's distribution across categories.

        We report per-group stats AND a one-way ANOVA F-test to determine
        whether group means differ significantly. We also compute eta-squared
        (effect size) because with millions of rows, p-values become
        trivially small even for negligible differences - effect size is
        what actually matters at scale.
        """
        mask = num.notna() & cat.notna()
        n = int(mask.sum())
        if n < 3:
            return {"kind": "num-cat", "n": n, "skipped": "insufficient_data"}

        df_local = pd.DataFrame({"num": num[mask], "cat": cat[mask].astype(str)})

        # Per-group statistics. These give the analyst an immediate sense of
        # which categories have different numeric behavior.
        grouped = df_local.groupby("cat")["num"]
        group_means = grouped.mean()
        group_stds = grouped.std()
        group_medians = grouped.median()
        group_counts = grouped.count()

        # Keep only groups with >= 2 samples for statistical testing.
        valid_groups = group_counts[group_counts >= 2].index
        groups = [df_local[df_local["cat"] == g]["num"].to_numpy() for g in valid_groups]

        result: Dict[str, Any] = {
            "kind": "num-cat",
            "n": n,
            "n_groups": int(len(valid_groups)),
            "group_means": {str(k): round(float(v), 4) for k, v in group_means.items()},
            "group_medians": {str(k): round(float(v), 4) for k, v in group_medians.items()},
            "group_stds": {str(k): round(float(v), 4) for k, v in group_stds.items()},
            "group_counts": {str(k): int(v) for k, v in group_counts.items()},
        }

        # ANOVA F-test: tests H0 that all group means are equal.
        if len(groups) >= 2:
            try:
                f_stat, p_val = stats.f_oneway(*groups)
                result["anova_f"] = round(float(f_stat), 6)
                result["anova_p"] = float(p_val)

                # Eta-squared effect size: proportion of variance explained
                # by the categorical grouping. Rules of thumb: 0.01 small,
                # 0.06 medium, 0.14 large.
                grand_mean = float(df_local["num"].mean())
                ss_between = sum(
                    len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups
                )
                ss_total = float(((df_local["num"] - grand_mean) ** 2).sum())
                eta_sq = ss_between / ss_total if ss_total > 0 else 0.0
                result["eta_squared"] = round(float(eta_sq), 6)
            except Exception as exc:
                logger.debug("ANOVA failed: %s", exc)

            # Kruskal-Wallis: non-parametric alternative to ANOVA. Assumes
            # nothing about normality, which matters for skewed features.
            try:
                h_stat, p_val = stats.kruskal(*groups)
                result["kruskal_h"] = round(float(h_stat), 6)
                result["kruskal_p"] = float(p_val)
            except Exception as exc:
                logger.debug("Kruskal failed: %s", exc)

        return result

    # ------------------------------------------------------------------
    # Categorical vs categorical
    # ------------------------------------------------------------------
    def categorical_categorical(
        self, a: pd.Series, b: pd.Series, name_a: str = "a", name_b: str = "b"
    ) -> Dict[str, Any]:
        """
        Test association between two categorical features.

        Chi-squared tests independence. Cramer's V is the effect size
        (0 = independent, 1 = perfect association). At scale, chi-squared
        p-values are always tiny, so Cramer's V is the signal we actually
        interpret.
        """
        mask = a.notna() & b.notna()
        n = int(mask.sum())
        if n < 3:
            return {"kind": "cat-cat", "n": n, "skipped": "insufficient_data"}

        ct = pd.crosstab(a[mask], b[mask])
        if ct.size == 0 or ct.shape[0] < 2 or ct.shape[1] < 2:
            return {"kind": "cat-cat", "n": n, "skipped": "degenerate_table"}

        result: Dict[str, Any] = {
            "kind": "cat-cat",
            "n": n,
            "contingency_shape": list(ct.shape),
        }

        try:
            chi2, p, dof, _ = stats.chi2_contingency(ct)
            result["chi2"] = round(float(chi2), 6)
            result["chi2_p"] = float(p)
            result["dof"] = int(dof)

            # Cramer's V = sqrt(chi2 / (n * (min(r, c) - 1)))
            # This normalizes chi-squared to [0, 1] for interpretability.
            min_dim = min(ct.shape) - 1
            cramers_v = float(np.sqrt(chi2 / (n * min_dim))) if min_dim > 0 else 0.0
            result["cramers_v"] = round(cramers_v, 6)
        except Exception as exc:
            logger.debug("Chi2 failed: %s", exc)

        # Mutual information for categorical targets via the classifier
        # estimator. Again captures non-linear association.
        try:
            mi_sample = min(n, 5000)
            idx = np.random.default_rng(42).choice(n, size=mi_sample, replace=False)
            mi = mutual_info_classif(
                pd.factorize(a[mask])[0][idx].reshape(-1, 1),
                pd.factorize(b[mask])[0][idx],
                random_state=42,
            )[0]
            result["mutual_info"] = round(float(mi), 6)
        except Exception as exc:
            logger.debug("MI failed: %s", exc)

        result["flags"] = {
            "strong_association": result.get("cramers_v", 0.0) > 0.5,
            "moderate_association": 0.3 < result.get("cramers_v", 0.0) <= 0.5,
        }
        return result

    # ------------------------------------------------------------------
    # Orchestrator
    # ------------------------------------------------------------------
    def run(
        self,
        df: pd.DataFrame,
        target: Optional[str] = None,
        include: Optional[List[str]] = None,
        exclude: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Run pairwise bivariate analysis.

        Parameters
        ----------
        df : pd.DataFrame
        target : Optional[str]
            If provided, only pairs involving the target are analyzed. This
            is the common case during feature selection - you care about
            each feature's relationship with the label, not all pairs.
        include, exclude : Optional[List[str]]
            Column filters.

        Returns
        -------
        dict with "pairs" mapping "col_a__col_b" -> analysis dict.
        """
        cols = list(df.columns)
        if include is not None:
            cols = [c for c in cols if c in include]
        if exclude is not None:
            cols = [c for c in cols if c not in exclude]

        # Build pair list. If target is given, only target-others pairs.
        pairs: List[tuple[str, str]] = []
        if target is not None and target in cols:
            others = [c for c in cols if c != target]
            pairs = [(target, o) for o in others]
        else:
            for i, c1 in enumerate(cols):
                for c2 in cols[i + 1 :]:
                    pairs.append((c1, c2))

        # Enforce the pair cap.
        if len(pairs) > self.max_pairs:
            logger.warning(
                "Pair count %d exceeds cap %d; sampling %d pairs",
                len(pairs),
                self.max_pairs,
                self.max_pairs,
            )
            rng = np.random.default_rng(42)
            idx = rng.choice(len(pairs), size=self.max_pairs, replace=False)
            pairs = [pairs[i] for i in idx]

        results: Dict[str, Any] = {"pairs": {}}
        for c1, c2 in pairs:
            key = f"{c1}__{c2}"
            try:
                t1 = pd.api.types.is_numeric_dtype(df[c1])
                t2 = pd.api.types.is_numeric_dtype(df[c2])
                if t1 and t2:
                    results["pairs"][key] = self.numeric_numeric(df[c1], df[c2], c1, c2)
                elif t1 and not t2:
                    results["pairs"][key] = self.numeric_categorical(df[c1], df[c2], c1, c2)
                elif not t1 and t2:
                    results["pairs"][key] = self.numeric_categorical(df[c2], df[c1], c2, c1)
                else:
                    results["pairs"][key] = self.categorical_categorical(df[c1], df[c2], c1, c2)
            except Exception as exc:
                logger.warning("Bivariate failed for %s: %s", key, exc)
                results["pairs"][key] = {"error": str(exc)}

        # Summary: count strong associations for a quick read.
        results["summary"] = {
            "n_pairs": len(results["pairs"]),
            "n_strong_linear": sum(
                1
                for p in results["pairs"].values()
                if p.get("flags", {}).get("strong_linear", False)
            ),
            "n_strong_association": sum(
                1
                for p in results["pairs"].values()
                if p.get("flags", {}).get("strong_association", False)
            ),
        }
        return results