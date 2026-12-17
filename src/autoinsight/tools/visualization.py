"""Feature-versus-target plots. The plot type follows the column types.

Uses Figure objects rather than pyplot, which is not safe across concurrent job threads.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from autoinsight.tools.preprocessing import is_textual

logger = logging.getLogger("autoinsight.tools.visualization")

PLOT_ROWS = 2_000
COLOR = "#2a78d6"


def plot_features(
    df: pd.DataFrame, features: list[str], target: str, task_type: str, output_dir: Path, seed: int
) -> list[str]:
    """Write one PNG per feature and return the file names."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sample = df if len(df) <= PLOT_ROWS else df.sample(PLOT_ROWS, random_state=seed)
    written: list[str] = []
    for i, feature in enumerate(features, 1):
        name = f"{i:02d}_{re.sub(r'[^A-Za-z0-9_-]+', '_', feature)[:60]}.png"
        try:
            figure = _plot(sample[[feature, target]].dropna(), feature, target, task_type == "classification")
            figure.savefig(output_dir / name, dpi=120, bbox_inches="tight")
            written.append(name)
        except Exception as exc:
            logger.warning("Plot for '%s' skipped: %s", feature, exc)
    return written


def _top_levels(s: pd.Series, n: int) -> list[str]:
    return s.astype(str).value_counts().head(n).index.tolist()


def _plot(df: pd.DataFrame, feature: str, target: str, classify: bool) -> Figure:
    figure = Figure(figsize=(8, 5))
    ax = figure.subplots()
    categorical = is_textual(df[feature]) or df[feature].nunique() <= 2
    if classify:
        levels = _top_levels(df[target], 8)
        df = df[df[target].astype(str).isin(levels)].assign(**{target: lambda d: d[target].astype(str)})
    if categorical:
        shown = _top_levels(df[feature], 12)
        df = df[df[feature].astype(str).isin(shown)].assign(**{feature: lambda d: d[feature].astype(str)})

    if classify and categorical:
        shares = pd.crosstab(df[feature], df[target], normalize="index").reindex(shown)[levels]
        sns.heatmap(shares, annot=True, fmt=".0%", cmap="Blues", vmin=0, vmax=1, ax=ax)
        title = f"Share of each {target} by {feature}"
    elif classify:
        sns.boxplot(data=df, x=target, y=feature, order=levels, color=COLOR, ax=ax)
        title = f"{feature} by {target}"
    elif categorical:
        sns.boxplot(data=df, x=feature, y=target, order=shown, color=COLOR, ax=ax)
        title = f"{target} by {feature}"
    else:
        sns.regplot(data=df.astype(float), x=feature, y=target, color=COLOR, ax=ax,
                    scatter_kws={"alpha": 0.4, "s": 18}, line_kws={"color": "#0b0b0b"})
        title = f"{target} against {feature}"
    ax.set_title(title)
    if len(ax.get_xticklabels()) > 5 and (categorical or classify):
        ax.tick_params(axis="x", rotation=30)
    return figure
