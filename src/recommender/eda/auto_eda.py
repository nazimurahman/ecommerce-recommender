"""
Automated EDA: orchestrates all analyzers, produces a JSON + HTML report.

This module is the "one call gets everything" entry point used by the CLI
and by notebooks. It wires together:
  - UnivariateAnalyzer
  - BivariateAnalyzer
  - MultivariateAnalyzer
  - StatisticalAnalyzer
  - EDAVisualizer

And produces:
  - `eda_report.json`  (machine-readable, full detail)
  - `eda_report.html`  (human-readable summary with embedded plots)
  - `plots/*.png`      (all generated visualizations)

The HTML report is generated with the built-in `string.Template` rather
than Jinja2 to keep the dependency footprint small. For richer templating
at MAANG scale you would typically use Jinja2 + a shared CSS theme.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from string import Template
from typing import Any, Dict, Optional

import pandas as pd

from recommender.eda.bivariate import BivariateAnalyzer
from recommender.eda.multivariate import MultivariateAnalyzer
from recommender.eda.statistical_analysis import StatisticalAnalyzer
from recommender.eda.univariate import UnivariateAnalyzer
from recommender.eda.visualization import EDAVisualizer

logger = logging.getLogger(__name__)

# A minimal HTML template. In production you would move this to a .html
# file and use Jinja2; here it is inline for portability.
_HTML_TEMPLATE = Template("""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>EDA Report - $project_name</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         margin: 24px; color: #1f2937; }
  h1, h2, h3 { color: #111827; }
  table { border-collapse: collapse; width: 100%; margin: 12px 0; }
  th, td { border: 1px solid #e5e7eb; padding: 6px 10px; font-size: 13px; }
  th { background: #f3f4f6; text-align: left; }
  .section { margin: 28px 0; }
  .meta { color: #6b7280; font-size: 13px; }
  .flags span { display: inline-block; margin-right: 6px; padding: 2px 6px;
                border-radius: 4px; font-size: 11px; }
  .flag-warn { background: #fef3c7; color: #92400e; }
  .flag-ok { background: #dcfce7; color: #166534; }
  img { max-width: 100%; margin: 8px 0; border: 1px solid #e5e7eb; }
  code { background: #f3f4f6; padding: 1px 4px; border-radius: 3px; }
</style>
</head>
<body>
<h1>Exploratory Data Analysis Report</h1>
<p class="meta">Project: $project_name | Generated: $generated_at | Rows: $n_rows | Columns: $n_cols</p>

<div class="section">
  <h2>1. Univariate Summary</h2>
  $univariate_table
</div>

<div class="section">
  <h2>2. Bivariate Highlights</h2>
  $bivariate_highlights
</div>

<div class="section">
  <h2>3. Multivariate Summary</h2>
  $multivariate_summary
</div>

<div class="section">
  <h2>4. Statistical Tests</h2>
  $statistical_summary
</div>

<div class="section">
  <h2>5. Plots</h2>
  $plots_section
</div>

</body>
</html>
""")


class AutoEDA:
    """
    Orchestrates the full EDA pipeline.

    Parameters
    ----------
    output_dir : Path
        Directory where JSON, HTML, and plots are written.
    project_name : str
        Human-readable project name shown in the report header.
    sample_size : Optional[int]
        If provided, the input DataFrame is sampled to this size before
        analysis. Useful for very large datasets where full EDA is slow.
    """

    def __init__(
        self,
        output_dir: Path,
        project_name: str = "ecommerce-recommender",
        sample_size: Optional[int] = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir = self.output_dir / "plots"
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        self.project_name = project_name
        self.sample_size = sample_size

    def run(
        self,
        df: pd.DataFrame,
        target: Optional[str] = None,
        generate_plots: bool = True,
    ) -> Dict[str, Any]:
        """
        Execute the full EDA pipeline.

        Returns the JSON-serializable report dict. Also writes
        `eda_report.json` and `eda_report.html` to `output_dir`.
        """
        # Optional sampling for tractability.
        if self.sample_size is not None and len(df) > self.sample_size:
            df = df.sample(n=self.sample_size, random_state=42).reset_index(drop=True)
            logger.info("Sampled data to %d rows for EDA", len(df))

        report: Dict[str, Any] = {
            "meta": {
                "project_name": self.project_name,
                "generated_at": datetime.utcnow().isoformat(),
                "n_rows": int(len(df)),
                "n_columns": int(len(df.columns)),
                "columns": list(df.columns),
                "target": target,
            }
        }

        # 1. Univariate.
        logger.info("Running univariate analysis...")
        report["univariate"] = UnivariateAnalyzer().run(df)

        # 2. Bivariate. If target is given, focus on target pairs; otherwise
        #    full pairwise (capped by the analyzer).
        logger.info("Running bivariate analysis...")
        report["bivariate"] = BivariateAnalyzer().run(df, target=target)

        # 3. Multivariate.
        logger.info("Running multivariate analysis...")
        report["multivariate"] = MultivariateAnalyzer().run(df, target=target)

        # 4. Statistical tests.
        logger.info("Running statistical tests...")
        report["statistical"] = StatisticalAnalyzer().run(df)

        # 5. Plots.
        if generate_plots:
            logger.info("Generating plots...")
            try:
                plot_paths = EDAVisualizer(self.plots_dir).run(df, target=target)
                report["plots"] = {
                    k: [str(p) for p in v] for k, v in plot_paths.items()
                }
            except Exception as exc:
                logger.warning("Plot generation failed: %s", exc)
                report["plots"] = {"error": str(exc)}

        # Persist JSON.
        json_path = self.output_dir / "eda_report.json"
        json_path.write_text(json.dumps(report, default=str, indent=2))
        logger.info("Wrote JSON report to %s", json_path)

        # Persist HTML.
        html_path = self.output_dir / "eda_report.html"
        html = self._render_html(report)
        html_path.write_text(html)
        logger.info("Wrote HTML report to %s", html_path)

        report["artifacts"] = {"json": str(json_path), "html": str(html_path)}
        return report

    # ------------------------------------------------------------------
    # HTML rendering helpers
    # ------------------------------------------------------------------
    def _render_html(self, report: Dict[str, Any]) -> str:
        """
        Render the report dict into HTML.

        Each section renderer returns an HTML fragment; this method is
        intentionally simple to keep it auditable.
        """
        meta = report["meta"]
        return _HTML_TEMPLATE.safe_substitute(
            project_name=meta["project_name"],
            generated_at=meta["generated_at"],
            n_rows=meta["n_rows"],
            n_cols=meta["n_columns"],
            univariate_table=self._render_univariate(meta, report["univariate"]),
            bivariate_highlights=self._render_bivariate(report["bivariate"]),
            multivariate_summary=self._render_multivariate(report["multivariate"]),
            statistical_summary=self._render_statistical(report["statistical"]),
            plots_section=self._render_plots(report.get("plots", {})),
        )

    def _render_univariate(self, meta: Dict[str, Any], uni: Dict[str, Any]) -> str:
        """Render a summary table of all univariate features."""
        rows = []
        for name, feat in uni.get("features", {}).items():
            if "error" in feat:
                rows.append(f"<tr><td>{name}</td><td colspan='6'>ERROR: {feat['error']}</td></tr>")
                continue
            if feat.get("type") == "numeric":
                flags = feat.get("flags", {})
                flag_html = "".join(
                    f"<span class='flag-warn'>{k}</span>"
                    for k, v in flags.items() if v
                )
                rows.append(
                    f"<tr><td>{name}</td><td>numeric</td>"
                    f"<td>{feat.get('count', 0)}</td>"
                    f"<td>{feat.get('missing_pct', 0)}%</td>"
                    f"<td>{feat.get('mean', '')}</td>"
                    f"<td>{feat.get('std', '')}</td>"
                    f"<td class='flags'>{flag_html}</td></tr>"
                )
            elif feat.get("type") == "categorical":
                flags = feat.get("flags", {})
                flag_html = "".join(
                    f"<span class='flag-warn'>{k}</span>"
                    for k, v in flags.items() if v
                )
                rows.append(
                    f"<tr><td>{name}</td><td>categorical</td>"
                    f"<td>{feat.get('count', 0)}</td>"
                    f"<td>{feat.get('missing_pct', 0)}%</td>"
                    f"<td>cardinality={feat.get('cardinality', '')}</td>"
                    f"<td>entropy={feat.get('entropy_bits', '')}</td>"
                    f"<td class='flags'>{flag_html}</td></tr>"
                )
            else:
                rows.append(
                    f"<tr><td>{name}</td><td>{feat.get('type', '')}</td>"
                    f"<td>{feat.get('count', 0)}</td><td colspan='4'></td></tr>"
                )
        return (
            "<table><thead><tr>"
            "<th>Feature</th><th>Type</th><th>Count</th><th>Missing</th>"
            "<th>Mean/Card</th><th>Std/Entropy</th><th>Flags</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
        )

    def _render_bivariate(self, bi: Dict[str, Any]) -> str:
        """Render top bivariate findings as a bullet list."""
        pairs = bi.get("pairs", {})
        # Collect strong signals for the highlight list.
        highlights = []
        for key, p in pairs.items():
            flags = p.get("flags", {})
            if flags.get("strong_linear") or flags.get("strong_association"):
                highlights.append((key, p))
        if not highlights:
            return "<p>No strong bivariate associations detected above threshold.</p>"
        # Sort by absolute correlation / effect size descending.
        def score(item):
            key, p = item
            return abs(
                p.get("spearman_r", p.get("cramers_v", 0.0)) or 0.0
            )
        highlights.sort(key=score, reverse=True)
        items = "".join(
            f"<li><code>{k}</code> - {self._bivariate_line(p)}</li>"
            for k, p in highlights[:25]
        )
        return f"<ul>{items}</ul>"

    @staticmethod
    def _bivariate_line(p: Dict[str, Any]) -> str:
        """Compact one-line summary of a bivariate result."""
        parts = []
        if "spearman_r" in p:
            parts.append(f"spearman r={p['spearman_r']}")
        if "pearson_r" in p:
            parts.append(f"pearson r={p['pearson_r']}")
        if "cramers_v" in p:
            parts.append(f"Cramer V={p['cramers_v']}")
        if "mutual_info" in p:
            parts.append(f"MI={p['mutual_info']}")
        return ", ".join(parts) or "no metrics"

    def _render_multivariate(self, mv: Dict[str, Any]) -> str:
        """Render PCA, VIF, and high-correlation pairs."""
        parts = []

        # PCA summary.
        pca = mv.get("pca", {})
        if pca and "error" not in pca:
            parts.append(
                f"<p>PCA: {pca.get('n_components_for_90pct', '?')} components "
                f"explain 90% of variance "
                f"(compression ratio {pca.get('compression_ratio', '?')}).</p>"
            )

        # High-correlation pairs.
        corr = mv.get("correlation_spearman", {})
        high = corr.get("high_corr_pairs", [])
        if high:
            items = "".join(
                f"<li><code>{p['feature_a']}</code> <-> <code>{p['feature_b']}</code>"
                f" (r={p['corr']})</li>" for p in high[:15]
            )
            parts.append(f"<h3>Highly correlated pairs</h3><ul>{items}</ul>")

        # High-VIF features.
        vif = mv.get("vif", {})
        high_vif = vif.get("high_collinearity", [])
        if high_vif:
            items = "".join(
                f"<li><code>{d['feature']}</code> VIF={d['vif']}</li>"
                for d in high_vif[:15]
            )
            parts.append(f"<h3>High collinearity (VIF > threshold)</h3><ul>{items}</ul>")

        return "".join(parts) or "<p>No multivariate highlights.</p>"

    def _render_statistical(self, st: Dict[str, Any]) -> str:
        """Render normality findings with FDR correction."""
        fdr = st.get("normality_fdr", {})
        if not fdr:
            return "<p>No statistical tests were run.</p>"
        rows = []
        for col, p, rej in zip(
            fdr.get("columns", []),
            fdr.get("adjusted_p", []),
            fdr.get("rejected", []),
        ):
            verdict = "non-normal" if rej else "normal (not rejected)"
            rows.append(f"<tr><td>{col}</td><td>{p}</td><td>{verdict}</td></tr>")
        return (
            "<table><thead><tr><th>Feature</th><th>Adjusted p</th><th>Verdict</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
        )

    def _render_plots(self, plots: Dict[str, Any]) -> str:
        """Embed plot images as relative links."""
        if not plots:
            return "<p>No plots generated.</p>"
        parts = []
        for category, paths in plots.items():
            if not isinstance(paths, list):
                continue
            parts.append(f"<h3>{category.title()}</h3>")
            for p in paths[:30]:  # cap to keep HTML small
                # Use a path relative to the report file.
                try:
                    rel = Path(p).relative_to(self.output_dir)
                    src = str(rel)
                except ValueError:
                    src = p
                parts.append(f"<img src='{src}' alt='{Path(p).stem}'/>")
        return "".join(parts)


# ----------------------------------------------------------------------
# Convenience function for notebooks and CLI
# ----------------------------------------------------------------------
def run_auto_eda(
    df: pd.DataFrame,
    output_dir: Path,
    target: Optional[str] = None,
    sample_size: Optional[int] = None,
    generate_plots: bool = True,
) -> Dict[str, Any]:
    """
    Convenience wrapper: run the full AutoEDA pipeline and return the report.

    Example
    -------
    >>> report = run_auto_eda(df, Path("reports/eda"), target="purchase")
    """
    return AutoEDA(
        output_dir=output_dir,
        sample_size=sample_size,
    ).run(df, target=target, generate_plots=generate_plots)