"""
Visualization module for EDA.

Design principles:
  1. Headless-safe: all plots use the Agg backend so they render in
     servers, CI, and Docker containers without a display.
  2. Deterministic: fixed color palettes, fixed seeds, fixed figure sizes.
  3. Exportable: every plot returns a file path so reports can link to it.
  4. Memory-bounded: distributions are computed on samples when n is huge.

The visualizer does NOT depend on the analyzer outputs; it recomputes the
minimal statistics needed for each plot. This keeps plots self-contained
and testable in isolation.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

# Use a non-interactive backend so plots render in servers/CI.
# This MUST happen before importing pyplot.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

logger = logging.getLogger(__name__)

# A restrained, colorblind-friendly palette (Okabe-Ito). At MAANG, plots
# appear in dashboards reviewed by many stakeholders, so accessibility
# matters.
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]


class EDAVisualizer:
    """
    Generates and saves EDA plots.

    All methods return the path to the saved image so callers can embed
    them in HTML reports or MLflow artifacts.
    """

    def __init__(self, output_dir: Path, dpi: int = 120) -> None:
        # Ensure output directory exists.
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi

    # ------------------------------------------------------------------
    # Univariate plots
    # ------------------------------------------------------------------
    def histogram(self, series: pd.Series, name: str, bins: int = 50) -> Path:
        """
        Save a histogram with an overlaid kernel density estimate.

        For n > 1M we sample 100k rows because the histogram shape is
        indistinguishable and rendering 1M bars is wasteful.
        """
        s = series.dropna()
        if len(s) == 0:
            return self._save_empty(name, "histogram")

        # Subsample for tractability.
        if len(s) > 100_000:
            s = s.sample(n=100_000, random_state=42)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(s, bins=bins, color=PALETTE[0], alpha=0.7, edgecolor="white")
        # Overlay KDE for shape intuition.
        try:
            s.plot(kind="kde", ax=ax, color=PALETTE[1], linewidth=1.5)
        except Exception:
            # KDE can fail for discrete/constant data; the histogram still
            # conveys the distribution.
            pass
        ax.set_title(f"Distribution of {name}")
        ax.set_xlabel(name)
        ax.set_ylabel("Count")
        ax.grid(alpha=0.3)
        return self._save(fig, f"histogram_{name}")

    def boxplot(self, series: pd.Series, name: str) -> Path:
        """
        Save a horizontal boxplot. Boxplots make outliers visually obvious,
        which is the point of exploratory outlier inspection.
        """
        s = series.dropna()
        if len(s) == 0:
            return self._save_empty(name, "boxplot")
        fig, ax = plt.subplots(figsize=(8, 2.5))
        ax.boxplot(s.to_numpy(), vert=False, patch_artist=True,
                   boxprops=dict(facecolor=PALETTE[0], alpha=0.6))
        ax.set_title(f"Boxplot of {name}")
        ax.set_xlabel(name)
        ax.grid(alpha=0.3, axis="x")
        return self._save(fig, f"boxplot_{name}")

    def bar_chart(self, series: pd.Series, name: str, top_n: int = 20) -> Path:
        """
        Save a bar chart of the top-N categories. High-cardinality columns
        are truncated to top_n so the chart stays readable.
        """
        s = series.dropna().astype(str)
        if len(s) == 0:
            return self._save_empty(name, "bar_chart")
        counts = s.value_counts().head(top_n)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(range(len(counts)), counts.values, color=PALETTE[2], alpha=0.8)
        ax.set_xticks(range(len(counts)))
        ax.set_xticklabels(counts.index, rotation=45, ha="right")
        ax.set_title(f"Top {top_n} values of {name}")
        ax.set_ylabel("Count")
        ax.grid(alpha=0.3, axis="y")
        return self._save(fig, f"bar_{name}")

    # ------------------------------------------------------------------
    # Bivariate plots
    # ------------------------------------------------------------------
    def scatter(self, x: pd.Series, y: pd.Series, x_name: str, y_name: str) -> Path:
        """
        Save a scatter plot for two numeric features.

        We subsample to 5000 points. Beyond that, overplotting makes the
        chart a solid blob and rendering slows dramatically.
        """
        mask = x.notna() & y.notna()
        if mask.sum() < 2:
            return self._save_empty(f"{x_name}_vs_{y_name}", "scatter")
        df_local = pd.DataFrame({"x": x[mask], "y": y[mask]})
        if len(df_local) > 5000:
            df_local = df_local.sample(n=5000, random_state=42)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(df_local["x"], df_local["y"], s=6, alpha=0.4, color=PALETTE[0])
        ax.set_title(f"{y_name} vs {x_name}")
        ax.set_xlabel(x_name)
        ax.set_ylabel(y_name)
        ax.grid(alpha=0.3)
        return self._save(fig, f"scatter_{x_name}_vs_{y_name}")

    def correlation_heatmap(self, corr: pd.DataFrame, name: str = "correlation") -> Path:
        """
        Save a correlation heatmap. We plot the raw matrix; the analyzer
        handles extraction of high-correlation pairs.
        """
        if corr.empty or corr.shape[0] < 2:
            return self._save_empty(name, "heatmap")
        fig, ax = plt.subplots(figsize=(max(6, corr.shape[1] * 0.5), max(6, corr.shape[0] * 0.5)))
        im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(corr.shape[1]))
        ax.set_xticklabels(corr.columns, rotation=45, ha="right")
        ax.set_yticks(range(corr.shape[0]))
        ax.set_yticklabels(corr.index)
        fig.colorbar(im, ax=ax, label="Correlation")
        ax.set_title(f"{name} heatmap")
        return self._save(fig, name)

    # ------------------------------------------------------------------
    # Multivariate plots
    # ------------------------------------------------------------------
    def pca_variance_plot(self, explained_ratio: List[float], name: str = "pca_variance") -> Path:
        """
        Save a scree plot with cumulative variance overlay.
        """
        if not explained_ratio:
            return self._save_empty(name, "pca")
        fig, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(1, len(explained_ratio) + 1)
        ax.bar(x, explained_ratio, alpha=0.6, color=PALETTE[0], label="Explained variance ratio")
        ax2 = ax.twinx()
        ax2.plot(x, np.cumsum(explained_ratio), color=PALETTE[1], marker="o", label="Cumulative")
        ax.set_title("PCA scree plot")
        ax.set_xlabel("Component")
        ax.set_ylabel("Variance ratio")
        ax2.set_ylabel("Cumulative variance")
        ax.grid(alpha=0.3)
        return self._save(fig, name)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _save(self, fig: plt.Figure, name: str) -> Path:
        """Save a figure and close it to free memory."""
        out = self.output_dir / f"{name}.png"
        fig.tight_layout()
        fig.savefig(out, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)  # Critical: prevents memory leaks in long-running loops.
        return out

    def _save_empty(self, name: str, kind: str) -> Path:
        """Create a placeholder image when there is no data to plot."""
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, f"No data for {kind}\n{name}", ha="center", va="center")
        ax.axis("off")
        return self._save(fig, f"{kind}_{name}_EMPTY")

    # ------------------------------------------------------------------
    # Orchestrator
    # ------------------------------------------------------------------
    def run(self, df: pd.DataFrame, target: Optional[str] = None) -> Dict[str, List[str]]:
        """
        Generate a standard suite of EDA plots.

        Returns a dict mapping plot category -> list of saved file paths.
        """
        saved: Dict[str, List[str]] = {"univariate": [], "bivariate": [], "multivariate": []}
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        categorical_cols = [
            c for c in df.columns
            if not pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_datetime64_any_dtype(df[c])
        ]

        # Univariate plots.
        for c in numeric_cols:
            try:
                saved["univariate"].append(str(self.histogram(df[c], c)))
                saved["univariate"].append(str(self.boxplot(df[c], c)))
            except Exception as exc:
                logger.warning("Plot failed for %s: %s", c, exc)
        for c in categorical_cols:
            try:
                saved["univariate"].append(str(self.bar_chart(df[c], c)))
            except Exception as exc:
                logger.warning("Plot failed for %s: %s", c, exc)

        # Bivariate plots: scatter for top-variance numeric pairs.
        if len(numeric_cols) >= 2:
            variances = df[numeric_cols].var().sort_values(ascending=False)
            top = list(variances.head(5).index)
            for i in range(len(top)):
                for j in range(i + 1, len(top)):
                    try:
                        saved["bivariate"].append(
                            str(self.scatter(df[top[i]], df[top[j]], top[i], top[j]))
                        )
                    except Exception as exc:
                        logger.warning("Scatter failed: %s", exc)

        # Multivariate: correlation heatmap for top-variance numeric features.
        if len(numeric_cols) >= 2:
            try:
                variances = df[numeric_cols].var().sort_values(ascending=False)
                keep = list(variances.head(20).index)
                corr = df[keep].corr(method="spearman")
                saved["multivariate"].append(str(self.correlation_heatmap(corr)))
            except Exception as exc:
                logger.warning("Heatmap failed: %s", exc)

        return saved