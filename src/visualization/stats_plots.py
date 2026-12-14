from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats


def plot_chi_square_shares(shares: pd.DataFrame, row_col: str, col_col: str):
    figure = px.bar(shares, x="col_level", y="share", color="row_level", barmode="stack",
                    labels={"row_level": row_col, "col_level": col_col, "share": "Observed share"})
    figure.update_xaxes(type="category")
    figure.update_yaxes(tickformat=".0%", range=[0, 1])
    return figure


def _clean_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)


def plot_histogram_with_normal(series: pd.Series, column_name: str):
    """Create histogram with an estimated normal density curve."""
    x = _clean_numeric(series)
    fig = px.histogram(x=x, nbins=30, histnorm="probability density", title=f"Distribution — {column_name}")
    if len(x) >= 2 and x.std(ddof=1) > 0:
        grid = np.linspace(x.min(), x.max(), 200)
        density = stats.norm.pdf(grid, loc=x.mean(), scale=x.std(ddof=1))
        fig.add_trace(go.Scatter(x=grid, y=density, mode="lines", name="Normal fit"))
    fig.update_layout(xaxis_title=column_name, yaxis_title="Density")
    return fig


def plot_qq(series: pd.Series, column_name: str):
    """Create an interactive normal Q-Q plot."""
    x = _clean_numeric(series)
    if len(x) < 3:
        fig = go.Figure()
        fig.update_layout(title="Q-Q plot not available: insufficient data")
        return fig

    osm, osr = stats.probplot(x, dist="norm", fit=False)
    slope, intercept, r = stats.probplot(x, dist="norm", fit=True)[1]
    line_x = np.array([min(osm), max(osm)])
    line_y = intercept + slope * line_x

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=osm, y=osr, mode="markers", name="Observed quantiles"))
    fig.add_trace(go.Scatter(x=line_x, y=line_y, mode="lines", name="Reference line"))
    fig.update_layout(
        title=f"Normal Q-Q Plot — {column_name}",
        xaxis_title="Theoretical quantiles",
        yaxis_title="Observed quantiles",
    )
    return fig


def plot_before_after(before: pd.Series, after: pd.Series, before_name: str = "Before", after_name: str = "After"):
    """Create before/after paired plot."""
    pairs = pd.concat([before, after], axis=1).dropna()
    pairs.columns = [before_name, after_name]
    pairs = pairs.reset_index(drop=True)
    pairs["pair_id"] = pairs.index + 1
    long_df = pairs.melt(id_vars="pair_id", value_vars=[before_name, after_name], var_name="phase", value_name="value")

    fig = px.line(long_df, x="phase", y="value", color="pair_id", markers=True, title="Before / After paired plot")
    fig.update_layout(showlegend=False, xaxis_title="Phase", yaxis_title="Value")
    return fig


def plot_group_box(data: pd.DataFrame, value_col: str, group_col: str):
    """Box plot by group for test visualization."""
    return px.box(data, x=group_col, y=value_col, points="outliers", title=f"{value_col} by {group_col}")
