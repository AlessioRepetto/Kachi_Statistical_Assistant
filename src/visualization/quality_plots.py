from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats


def plot_pareto_chart(pareto_table: pd.DataFrame):
    fig = go.Figure()
    fig.add_trace(go.Bar(x=pareto_table["category"], y=pareto_table["count"], name="Count", yaxis="y1"))
    fig.add_trace(go.Scatter(x=pareto_table["category"], y=pareto_table["cumulative_percentage"], name="Cumulative %", yaxis="y2", mode="lines+markers"))
    fig.add_hline(y=80, line_dash="dash", yref="y2", annotation_text="80%")
    fig.update_layout(
        title="Pareto Chart",
        xaxis_title="Category",
        yaxis={"title": "Count"},
        yaxis2={"title": "Cumulative %", "overlaying": "y", "side": "right", "range": [0, 105]},
        legend={"orientation": "h", "y": 1.1},
    )
    return fig


def _add_limit_lines(fig, center: float, ucl: float, lcl: float):
    fig.add_hline(y=center, line_dash="solid", annotation_text="CL")
    fig.add_hline(y=ucl, line_dash="dash", annotation_text="UCL")
    fig.add_hline(y=lcl, line_dash="dash", annotation_text="LCL")


def plot_imr_chart(result: dict):
    values = result["values"]
    mr = result["moving_ranges"]
    i_limits = result["individual_limits"]
    mr_limits = result["mr_limits"]

    fig_i = go.Figure()
    fig_i.add_trace(go.Scatter(x=list(range(1, len(values) + 1)), y=values, mode="lines+markers", name="Individual"))
    _add_limit_lines(fig_i, i_limits["center"], i_limits["ucl"], i_limits["lcl"])
    fig_i.update_layout(title="I Chart", xaxis_title="Observation", yaxis_title="Value")

    fig_mr = go.Figure()
    fig_mr.add_trace(go.Scatter(x=list(range(2, len(values) + 1)), y=mr, mode="lines+markers", name="Moving Range"))
    _add_limit_lines(fig_mr, mr_limits["center"], mr_limits["ucl"], mr_limits["lcl"])
    fig_mr.update_layout(title="MR Chart", xaxis_title="Observation", yaxis_title="Moving Range")
    return fig_i, fig_mr


def plot_xbar_r_chart(result: dict):
    summary = result["summary"]
    x_limits = result["xbar_limits"]
    r_limits = result["r_limits"]

    points = list(range(1, len(summary) + 1))
    if result.get("chart_type") == "Xbar-S":  # the limits of each subgroup, with its own size
        fig_x = go.Figure()
        fig_x.add_trace(go.Scatter(x=points, y=summary["xbar"], mode="lines+markers", name="Xbar"))
        fig_x.add_hline(y=x_limits["center"], line_dash="solid", annotation_text="CL")
        for column, label in (("x_ucl", "UCL"), ("x_lcl", "LCL")):
            fig_x.add_trace(go.Scatter(x=points, y=summary[column], mode="lines", line={"dash": "dash", "shape": "hv"},
                                       name=label))
        fig_x.update_layout(title="Xbar Chart", xaxis_title="Subgroup", yaxis_title="Subgroup mean")
        fig_s = go.Figure()
        fig_s.add_trace(go.Scatter(x=points, y=summary["s"], mode="lines+markers", name="S"))
        for column, label in (("s_center", "CL"), ("s_ucl", "UCL"), ("s_lcl", "LCL")):
            fig_s.add_trace(go.Scatter(x=points, y=summary[column], mode="lines", line={"shape": "hv"}, name=label))
        fig_s.update_layout(title="S Chart", xaxis_title="Subgroup", yaxis_title="Standard deviation")
        return fig_x, fig_s

    fig_x = go.Figure()
    fig_x.add_trace(go.Scatter(x=list(range(1, len(summary) + 1)), y=summary["xbar"], mode="lines+markers", name="Xbar"))
    _add_limit_lines(fig_x, x_limits["center"], x_limits["ucl"], x_limits["lcl"])
    fig_x.update_layout(title="Xbar Chart", xaxis_title="Subgroup", yaxis_title="Subgroup mean")

    fig_r = go.Figure()
    fig_r.add_trace(go.Scatter(x=list(range(1, len(summary) + 1)), y=summary["range"], mode="lines+markers", name="Range"))
    _add_limit_lines(fig_r, r_limits["center"], r_limits["ucl"], r_limits["lcl"])
    fig_r.update_layout(title="R Chart", xaxis_title="Subgroup", yaxis_title="Range")
    return fig_x, fig_r


def plot_p_chart(result: dict):
    df = result["data"].reset_index(drop=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(range(1, len(df) + 1)), y=df["p"], mode="lines+markers", name="p"))
    fig.add_trace(go.Scatter(x=list(range(1, len(df) + 1)), y=df["center"], mode="lines", name="CL"))
    fig.add_trace(go.Scatter(x=list(range(1, len(df) + 1)), y=df["ucl"], mode="lines", name="UCL"))
    fig.add_trace(go.Scatter(x=list(range(1, len(df) + 1)), y=df["lcl"], mode="lines", name="LCL"))
    fig.update_layout(title="P Chart", xaxis_title="Sample", yaxis_title="Proportion defective")
    return fig


def plot_c_chart(result: dict, count_col: str):
    df = result["data"].reset_index(drop=True)
    limits = result["limits"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(range(1, len(df) + 1)), y=df[count_col], mode="lines+markers", name="Count"))
    _add_limit_lines(fig, limits["center"], limits["ucl"], limits["lcl"])
    fig.update_layout(title="C Chart", xaxis_title="Observation", yaxis_title="Defect count")
    return fig


def plot_capability_histogram(result: dict, value_col: str):
    x = result["values"]
    lsl, usl, target = result["lsl"], result["usl"], result["target"]
    mean = x.mean()
    std = x.std(ddof=1)
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=x, histnorm="probability density", nbinsx=30, name="Data"))
    if std > 0:
        grid = np.linspace(x.min(), x.max(), 300)
        if lsl is not None:
            grid = np.linspace(min(grid.min(), lsl), grid.max(), 300)
        if usl is not None:
            grid = np.linspace(grid.min(), max(grid.max(), usl), 300)
        fig.add_trace(go.Scatter(x=grid, y=stats.norm.pdf(grid, mean, std), mode="lines", name="Normal fit"))
    if lsl is not None:
        fig.add_vline(x=lsl, line_dash="dash", annotation_text="LSL")
    if usl is not None:
        fig.add_vline(x=usl, line_dash="dash", annotation_text="USL")
    if target is not None:
        fig.add_vline(x=target, line_dash="dot", annotation_text="Target")
    fig.update_layout(title=f"Capability Histogram — {value_col}", xaxis_title=value_col, yaxis_title="Density")
    return fig



def plot_cem_heatmap(matrix: pd.DataFrame):
    score_data = matrix.copy()
    if "input_variable" in score_data.columns:
        y = score_data["input_variable"].astype(str)
        score_data = score_data.drop(columns=["input_variable"])
    else:
        y = score_data.index.astype(str)
    fig = go.Figure(data=go.Heatmap(z=score_data.astype(float).values, x=score_data.columns, y=y, colorbar_title="Score"))
    fig.update_layout(title="Cause & Effect Matrix", xaxis_title="CTQ / Output", yaxis_title="Process input")
    return fig


def plot_cem_ranking(scores: pd.DataFrame):
    ordered = scores.sort_values("weighted_score", ascending=True)
    fig = go.Figure(go.Bar(x=ordered["weighted_score"], y=ordered["input_variable"], orientation="h"))
    fig.update_layout(title="Cause & Effect Matrix — Input Ranking", xaxis_title="Weighted score", yaxis_title="Input variable")
    return fig


def plot_fmea_rpn(ranked_fmea: pd.DataFrame):
    plot_df = ranked_fmea.sort_values("rpn", ascending=True).copy()
    labels = plot_df["failure_mode"].fillna("").astype(str)
    labels = labels.where(labels.str.len() > 0, plot_df.index.astype(str))
    fig = go.Figure(go.Bar(x=plot_df["rpn"], y=labels, orientation="h"))
    fig.update_layout(title="FMEA — RPN Ranking", xaxis_title="RPN", yaxis_title="Failure mode")
    return fig


def plot_fmea_severity_occurrence(ranked_fmea: pd.DataFrame):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ranked_fmea["occurrence"],
        y=ranked_fmea["severity"],
        mode="markers+text",
        text=ranked_fmea["failure_mode"].fillna("").astype(str),
        textposition="top center",
        marker={"size": ranked_fmea["detection"] * 3 + 8},
        name="Failure modes",
    ))
    fig.update_layout(title="FMEA — Severity vs Occurrence", xaxis_title="Occurrence", yaxis_title="Severity", xaxis_range=[0.5, 10.5], yaxis_range=[0.5, 10.5])
    return fig
