from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats


def plot_logistic_event_shares(shares: pd.DataFrame, x_col: str):
    figure = go.Figure()
    figure.add_bar(name="Observed", x=shares["group"], y=shares["observed_share"], customdata=shares["n"],
                   hovertemplate="%{x}: %{y:.1%} (%{customdata} rows)")
    figure.add_bar(name="Predicted", x=shares["group"], y=shares["predicted_share"],
                   hovertemplate="%{x}: %{y:.1%}")
    figure.update_layout(barmode="group", xaxis_title=x_col, yaxis_title="Event share")
    figure.update_xaxes(type="category")
    figure.update_yaxes(tickformat=".0%", range=[0, 1])
    return figure


def plot_residuals_vs_fitted(fitted: pd.Series, residuals: pd.Series, title: str = "Residuals vs fitted"):
    df = pd.DataFrame({"fitted": fitted, "residuals": residuals}).dropna()
    fig = px.scatter(df, x="fitted", y="residuals", title=title)
    fig.add_hline(y=0, line_dash="dash")
    fig.update_layout(xaxis_title="Fitted values", yaxis_title="Residuals")
    return fig


def plot_observed_vs_predicted(observed: pd.Series, predicted: pd.Series, title: str = "Observed vs predicted"):
    df = pd.DataFrame({"observed": observed, "predicted": predicted}).dropna()
    fig = px.scatter(df, x="observed", y="predicted", title=title)
    if len(df) > 0:
        lo = float(min(df["observed"].min(), df["predicted"].min()))
        hi = float(max(df["observed"].max(), df["predicted"].max()))
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Ideal fit"))
    fig.update_layout(xaxis_title="Observed", yaxis_title="Predicted")
    return fig


def plot_qq_residuals(residuals: pd.Series, title: str = "Normal Q-Q plot residuals"):
    x = pd.to_numeric(residuals, errors="coerce").dropna().astype(float)
    fig = go.Figure()
    if len(x) < 3:
        fig.update_layout(title="Q-Q plot not available: insufficient data")
        return fig
    osm, osr = stats.probplot(x, dist="norm", fit=False)
    slope, intercept, _ = stats.probplot(x, dist="norm", fit=True)[1]
    line_x = np.array([min(osm), max(osm)])
    line_y = intercept + slope * line_x
    fig.add_trace(go.Scatter(x=osm, y=osr, mode="markers", name="Residual quantiles"))
    fig.add_trace(go.Scatter(x=line_x, y=line_y, mode="lines", name="Reference line"))
    fig.update_layout(title=title, xaxis_title="Theoretical quantiles", yaxis_title="Residual quantiles")
    return fig


def plot_regression_line(data: pd.DataFrame, x_col: str, y_col: str, predictions: pd.Series | None = None):
    df = data[[x_col, y_col]].copy().dropna()
    fig = px.scatter(df, x=x_col, y=y_col, title=f"{y_col} vs {x_col}")
    if predictions is not None:
        pred_df = pd.DataFrame({x_col: data.loc[predictions.index, x_col], "predicted": predictions}).dropna().sort_values(x_col)
        fig.add_trace(go.Scatter(x=pred_df[x_col], y=pred_df["predicted"], mode="lines", name="OLS fit"))
    return fig


def plot_anova_box(data: pd.DataFrame, y_col: str, group_col: str, title: str | None = None):
    return px.box(data, x=group_col, y=y_col, points="outliers", title=title or f"{y_col} by {group_col}")


def plot_main_effects(data: pd.DataFrame, y_col: str, factor_col: str, title: str | None = None):
    df = data[[y_col, factor_col]].dropna().copy()
    summary = df.groupby(factor_col, as_index=False)[y_col].mean()
    return px.line(summary, x=factor_col, y=y_col, markers=True, title=title or f"Main effect — {factor_col}")


def plot_interaction(data: pd.DataFrame, y_col: str, factor_a: str, factor_b: str, title: str | None = None):
    df = data[[y_col, factor_a, factor_b]].dropna().copy()
    summary = df.groupby([factor_a, factor_b], as_index=False)[y_col].mean()
    return px.line(summary, x=factor_a, y=y_col, color=factor_b, markers=True, title=title or f"Interaction plot — {factor_a} × {factor_b}")
