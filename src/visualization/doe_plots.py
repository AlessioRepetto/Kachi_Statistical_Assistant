from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def plot_doe_run_order(plan: pd.DataFrame):
    fig = go.Figure(go.Scatter(x=plan["run_order"], y=plan["standard_order"], mode="lines+markers"))
    fig.update_layout(title="DOE randomization check", xaxis_title="Run order", yaxis_title="Standard order")
    return fig


def plot_main_effects(df: pd.DataFrame, response_col: str, factor_cols: list[str], mappings: dict[str, dict[str, object]]):
    fig = go.Figure()
    for factor in factor_cols:
        info = mappings[factor]
        enc_col = info["encoded_column"]
        tmp = pd.DataFrame({"response": pd.to_numeric(df[response_col], errors="coerce"), "coded": df[factor].map(info["mapping"])})
        means = tmp.dropna().groupby("coded")["response"].mean().reindex([-1.0, 1.0])
        fig.add_trace(
            go.Scatter(
                x=[str(info["low_level"]), str(info["high_level"])],
                y=means.values,
                mode="lines+markers",
                name=str(factor),
            )
        )
    fig.update_layout(title="DOE main effects plot", xaxis_title="Factor level", yaxis_title=f"Mean {response_col}")
    return fig


def plot_effects_pareto(effects_table: pd.DataFrame):
    data = effects_table.sort_values("absolute_effect", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=data["absolute_effect"],
            y=data["term"] if "term" in data.columns else data.iloc[:, 1],
            orientation="h",
            text=data["effect"].round(4),
            textposition="auto",
        )
    )
    fig.update_layout(title="DOE effects Pareto", xaxis_title="Absolute effect", yaxis_title="Term")
    return fig


def plot_interaction_effect(df: pd.DataFrame, response_col: str, factor_a: str, factor_b: str, mappings: dict[str, dict[str, object]]):
    info_a = mappings[factor_a]
    info_b = mappings[factor_b]
    tmp = pd.DataFrame(
        {
            "response": pd.to_numeric(df[response_col], errors="coerce"),
            factor_a: df[factor_a].astype(str),
            factor_b: df[factor_b].astype(str),
        }
    ).dropna()
    summary = tmp.groupby([factor_a, factor_b], as_index=False)["response"].mean()
    fig = px.line(summary, x=factor_a, y="response", color=factor_b, markers=True)
    fig.update_layout(title=f"Interaction plot: {factor_a} × {factor_b}", yaxis_title=f"Mean {response_col}")
    return fig


def plot_doe_residuals(predictions_df: pd.DataFrame):
    fig = px.scatter(predictions_df, x="predicted", y="residual")
    fig.add_hline(y=0, line_dash="dash")
    fig.update_layout(title="DOE residuals vs fitted", xaxis_title="Predicted", yaxis_title="Residual")
    return fig


def plot_doe_observed_vs_predicted(predictions_df: pd.DataFrame):
    fig = px.scatter(predictions_df, x="observed", y="predicted")
    min_val = min(predictions_df["observed"].min(), predictions_df["predicted"].min())
    max_val = max(predictions_df["observed"].max(), predictions_df["predicted"].max())
    fig.add_trace(go.Scatter(x=[min_val, max_val], y=[min_val, max_val], mode="lines", name="Ideal"))
    fig.update_layout(title="DOE observed vs predicted", xaxis_title="Observed", yaxis_title="Predicted")
    return fig


def plot_optimization_candidates(best_predicted: pd.DataFrame):
    data = best_predicted.head(20).copy()
    data["candidate"] = [f"#{i+1}" for i in range(len(data))]
    fig = px.bar(data, x="candidate", y="predicted_response", hover_data=list(best_predicted.columns))
    fig.update_layout(title="Top predicted DOE candidates", xaxis_title="Candidate", yaxis_title="Predicted response")
    return fig
