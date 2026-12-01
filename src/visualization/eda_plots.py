from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def plot_histogram(df: pd.DataFrame, column: str, group_col: str | None = None):
    """Create an histogram for a numeric column."""
    return px.histogram(
        df,
        x=column,
        color=group_col,
        marginal="box",
        nbins=30,
        title=f"Histogram — {column}",
    )


def plot_boxplot(df: pd.DataFrame, column: str, group_col: str | None = None):
    """Create a box plot for a numeric column, optionally by group."""
    return px.box(
        df,
        x=group_col,
        y=column,
        points="outliers",
        title=f"Box Plot — {column}",
    )


def plot_bar_chart(df: pd.DataFrame, column: str):
    """Create a frequency bar chart for a categorical column."""
    counts = df[column].value_counts(dropna=False).reset_index()
    counts.columns = [column, "count"]
    return px.bar(counts, x=column, y="count", title=f"Bar Chart — {column}")


def plot_scatter(df: pd.DataFrame, x_col: str, y_col: str, group_col: str | None = None):
    """Create a scatter plot between two numeric variables."""
    return px.scatter(
        df,
        x=x_col,
        y=y_col,
        color=group_col,
        trendline="ols",
        title=f"Scatter Plot — {y_col} vs {x_col}",
    )


def plot_line_chart(df: pd.DataFrame, x_col: str, y_col: str, group_col: str | None = None):
    """Create a line chart."""
    sorted_df = df.sort_values(x_col)
    return px.line(
        sorted_df,
        x=x_col,
        y=y_col,
        color=group_col,
        markers=True,
        title=f"Line Plot — {y_col} over {x_col}",
    )


def plot_correlation_heatmap(df: pd.DataFrame, columns: list[str] | None = None):
    """Create a correlation heatmap for numeric columns."""
    if columns is None:
        corr_df = df.select_dtypes(include=np.number)
    else:
        corr_df = df[columns].select_dtypes(include=np.number)

    corr = corr_df.corr()

    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            zmin=-1,
            zmax=1,
            colorbar={"title": "Correlation"},
        )
    )
    fig.update_layout(title="Correlation Heatmap")
    return fig
